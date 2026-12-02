"""Methods-aligned frozen-feature R2T-MIL training and locked evaluation."""
import argparse
import hashlib
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from rrt.rrt import RRTMIL
from .data import feature_index, SurvivalDataset, check_disjoint, ENDPOINTS
from .losses import survival_loss
from .metrics import concordance
from .reporting import dump, development_state, report_split


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('features','train','val','test','output'): p.add_argument('--'+key,required=True)
    p.add_argument('--external-test'); p.add_argument('--endpoint',choices=ENDPOINTS,default='os')
    p.add_argument('--lr',type=float,default=1e-6); p.add_argument('--epochs',type=int,default=200); p.add_argument('--batch-size','--batch_size',type=int,default=64)
    p.add_argument('--max-feat','--max_feat',type=int,default=20); p.add_argument('--weight-decay',type=float,default=1e-5)
    p.add_argument('--seed',type=int,default=3407); p.add_argument('--device',default='auto'); p.add_argument('--workers',type=int,default=0)
    p.add_argument('--normalization',choices=['batch','event'],default='batch'); p.add_argument('--bootstrap',type=int,default=1000); p.add_argument('--bootstrap-seed',type=int,default=42)
    p.add_argument('--horizons',nargs='+',type=int,default=[1095,1825]); p.add_argument('--no-plots',action='store_true')
    return p


def collect(model, loader, device):
    model.eval(); scores=[]; outcomes=[]; ids=[]
    with torch.inference_mode():
        for x,y,pid in loader:
            scores.append(model(x.to(device)).reshape(-1).cpu()); outcomes.append(y); ids.extend(pid)
    r=torch.cat(scores).numpy(); y=torch.cat(outcomes).numpy()
    if not np.isfinite(r).all(): raise RuntimeError('Nonfinite risk predictions')
    return ids,r,y


def sha256(path):
    with open(path,'rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    a=parser().parse_args(argv)
    if min(a.epochs,a.batch_size,a.max_feat,a.bootstrap,*a.horizons)<1 or a.lr<=0 or a.weight_decay<0 or a.workers<0: raise ValueError('Invalid training settings')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    grouped,dim=feature_index(a.features); endpoints=ENDPOINTS[a.endpoint]
    manifests={'train':a.train,'val':a.val,'test':a.test}
    if a.external_test: manifests['external_test']=a.external_test
    sets={name:SurvivalDataset(grouped,path,a.endpoint,a.max_feat,name=='train') for name,path in manifests.items()}; check_disjoint(sets)
    for name in ('train','val'):
        y=torch.stack([row[2] for row in sets[name].rows]).numpy()
        for i,ep in enumerate(endpoints):
            if concordance(y[:,i,0],y[:,i,1],np.zeros(len(y))) is None: raise ValueError(f'{name} {ep}: no comparable pairs')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise FileExistsError('Use an empty output directory to avoid mixing runs')
    model_args=dict(input_dim=dim,mlp_dim=2048,trans_dim=128,n_classes=1,trans_dropout=.1,dropout=.5)
    config=vars(a)|{'model':model_args,'optimizer':'AdamW','scheduler':'CosineAnnealingLR','risk_sets':'mini-batch Breslow','torch_version':str(torch.__version__),'actual_device':str(device),'feature_sha256':sha256(a.features),'manifest_sha256':{k:sha256(v) for k,v in manifests.items()},'counts':{k:len(v) for k,v in sets.items()}}
    dump(out/'config.json',config)
    model=RRTMIL(**model_args).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=a.weight_decay); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs)
    train_loader=DataLoader(sets['train'],batch_size=a.batch_size,shuffle=True,num_workers=a.workers,generator=torch.Generator().manual_seed(a.seed))
    evalsets={name:SurvivalDataset(grouped,path,a.endpoint,a.max_feat,False) for name,path in manifests.items()}
    loaders={k:DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=a.workers) for k,ds in evalsets.items()}
    best=-np.inf; best_epoch=None; history=[]
    for epoch in range(1,a.epochs+1):
        model.train(); total=0.; n=0; skipped=0; lr=opt.param_groups[0]['lr']
        for x,y,_ in train_loader:
            if not y[:,:,1].any(): skipped+=1; continue
            opt.zero_grad(set_to_none=True); loss=survival_loss(model(x.to(device)),y.to(device),a.normalization)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite Cox loss')
            loss.backward(); opt.step(); total+=float(loss.detach())*len(x); n+=len(x)
        if not n: raise RuntimeError('No event-bearing training batches')
        scheduler.step(); _,r,y=collect(model,loaders['val'],device)
        cs=[concordance(y[:,i,0],y[:,i,1],r) for i in range(len(endpoints))]
        metric=float(np.mean(cs)) if all(c is not None for c in cs) else None
        history.append({'epoch':epoch,'lr':lr,'train_loss':total/n,'skipped_no_event_batches':skipped,'val_selection_c':metric,**{f'val_{ep}_c':c for ep,c in zip(endpoints,cs)}})
        print(f'Epoch {epoch}/{a.epochs} validation C={metric}',flush=True)
        if metric is not None and metric>best:
            best=metric; best_epoch=epoch; torch.save(model.state_dict(),out/'best.pt')
    pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    if best_epoch is None: raise RuntimeError('No valid validation checkpoint')
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True),strict=True)
    _,r,y=collect(model,loaders['train'],device); state=development_state(r,y,endpoints,a.horizons); dump(out/'development_state.json',state)
    result={}
    for name,loader in loaders.items():
        ids,r,y=collect(model,loader,device)
        result[name]=report_split(out/name,ids,r,y,endpoints,state,a.horizons,a.bootstrap,a.bootstrap_seed,not a.no_plots)
    dump(out/'summary.json',{'best_epoch':best_epoch,'validation_selection_c':best,'splits':result})
    print('Completed locked evaluation:', {k:{ep:v['c_index'] for ep,v in m.items()} for k,m in result.items()},flush=True)

if __name__=='__main__': main()
