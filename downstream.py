"""Patient-level frozen-feature training with explicit, disjoint splits."""
import argparse
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score

REPORT_GROUPS = (6,6,6,6,6,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,2,2,2,2)
assert sum(REPORT_GROUPS)==79

class PatientDataset(Dataset):
    def __init__(self, features, manifest, task, max_feat, train=False):
        frame=pd.read_csv(manifest,dtype=str,keep_default_na=False)
        if 'patient_id' not in frame or frame.patient_id.duplicated().any() or (frame.patient_id=='').any():
            raise ValueError('Expected one row per distinct patient_id')
        grouped={}
        for pid, feat in zip(features['patient_id'],features['feat']): grouped.setdefault(pid,[]).append(feat)
        self.rows=[]; self.train=train; self.max_feat=max_feat
        for row in frame.to_dict('records'):
            pid=row['patient_id']
            if pid not in grouped: raise ValueError(f'No features for {pid}')
            if task=='survival':
                t=float(row['time_days']); e=float(row['event'])
                if not np.isfinite(t) or t<0 or e not in (0,1): raise ValueError('Invalid survival outcome')
                y=torch.tensor([t,e],dtype=torch.float64)
            elif task=='report':
                v=str(row['structure_class']).split('_')[-1]
                if len(v)!=len(REPORT_GROUPS) or not v.isdigit(): raise ValueError('Expected 26 ordered categorical digits')
                y=torch.tensor([int(k) for k in v]);
                if any(a>=b for a,b in zip(y,REPORT_GROUPS)): raise ValueError('Report label out of group range')
            else:
                y=torch.tensor(int(row['label']));
                if y<0: raise ValueError('Negative class')
            self.rows.append((pid,torch.stack(grouped[pid]).float(),y))
        if not self.rows: raise ValueError('Empty patient manifest')
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        pid,x,y=self.rows[i]
        if self.train: x=x[torch.randperm(len(x))]
        x=x[:self.max_feat]
        x=torch.cat([x, x.new_zeros(self.max_feat-len(x),x.shape[1])])
        return x,y,pid

def cox_loss(risk,y):
    """Compatibility wrapper for the earlier event-normalized helper."""
    from survival.losses import cox_loss as loss
    return loss(risk,y,normalization='event')

def objective(task,logits,y):
    if task=='survival': return cox_loss(logits,y)
    if task=='classification': return nn.functional.cross_entropy(logits,y)
    # Preserve the supplied MIL-Report grouped CE + binary absence auxiliary BCE.
    losses=[]
    for i,g in enumerate(logits.split(REPORT_GROUPS,dim=1)):
        losses.append(nn.functional.cross_entropy(g,y[:,i])+nn.functional.binary_cross_entropy_with_logits(g[:,0],(y[:,i]==0).float()))
    return torch.stack(losses).mean()

def auc(y,p):
    try:
        if p.shape[1]==2: return float(roc_auc_score(y,p[:,1]))
        return float(roc_auc_score(y,p,multi_class='ovo',average='macro',labels=np.arange(p.shape[1])))
    except ValueError: return float('nan')

def evaluate(model,loader,task,device):
    model.eval(); out=[]; yy=[]; ids=[]
    with torch.inference_mode():
        for x,y,pid in loader:
            out.append(model(x.to(device)).cpu()); yy.append(y); ids+=list(pid)
    l=torch.cat(out); y=torch.cat(yy)
    result={'patient_id':ids,'logits':l,'targets':y}
    if task=='survival':
        from survival.metrics import concordance
        result['risk_score']=l.flatten()
        return concordance(y[:,0].numpy(),y[:,1].numpy(),l.flatten().numpy()),result
    groups=[l] if task=='classification' else l.split(REPORT_GROUPS,dim=1)
    labels=[y] if task=='classification' else y.T
    ps=[g.softmax(dim=1) for g in groups]
    scores=[auc(t.numpy(),p.numpy()) for t,p in zip(labels,ps)]
    result.update(probabilities=torch.cat(ps,dim=1), group_auroc=scores, group_accuracy=[float(accuracy_score(t,p.argmax(1))) for t,p in zip(labels,ps)])
    finite=[s for s in scores if np.isfinite(s)]
    return float(np.mean(finite)) if finite else float('nan'),result

def run(task):
    if task == 'survival':
        from survival.train import main
        return main()
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('features','train','val','test','output'): p.add_argument('--'+key,required=True)
    p.add_argument('--lr',type=float,required=True)
    p.add_argument('--epochs',type=int,default=200); p.add_argument('--batch_size',type=int,default=32)
    p.add_argument('--patience',type=int,default=50); p.add_argument('--max_feat',type=int,default=30 if task=='report' else 20)
    p.add_argument('--num_classes',type=int,required=task=='classification'); p.add_argument('--device',default='auto'); p.add_argument('--seed',type=int,default=3407)
    a=p.parse_args(); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if a.max_feat<1 or a.epochs<1 or a.batch_size<1: p.error('Positive max_feat, epochs and batch_size required')
    from rrt.rrt import RRTMIL
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else torch.device(a.device)
    f=torch.load(a.features,map_location='cpu',weights_only=True)
    if 'patient_id' not in f or len(f['patient_id'])!=len(f['feat']): raise ValueError('Use revised feature extraction output with patient IDs')
    sets=[PatientDataset(f,m,task,a.max_feat,i==0) for i,m in enumerate((a.train,a.val,a.test))]
    ids=[{r[0] for r in ds.rows} for ds in sets]
    if any(ids[i]&ids[j] for i in range(3) for j in range(i)): raise ValueError('Patient leakage across partitions')
    if task=='classification' and (a.num_classes<2 or any(r[2]>=a.num_classes for ds in sets for r in ds.rows)): raise ValueError('Invalid declared num_classes')
    n=79 if task=='report' else a.num_classes
    model=RRTMIL(input_dim=f['feat'].shape[1],mlp_dim=2048,trans_dim=128,n_classes=n,trans_dropout=.1,dropout=.8).to(device)
    opt=torch.optim.NAdam(model.parameters(),lr=a.lr,weight_decay=1e-5)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs)
    loaders=[DataLoader(ds,batch_size=a.batch_size,shuffle=i==0) for i,ds in enumerate(sets)]
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); (out/'config.json').write_text(json.dumps(vars(a)|{'task':task},indent=2))
    best=float('-inf'); best_epoch=-1
    for epoch in range(a.epochs):
        model.train()
        for x,y,_ in loaders[0]:
            opt.zero_grad(); loss=objective(task,model(x.to(device)),y.to(device)); loss.backward(); opt.step()
        schedule.step(); metric,_=evaluate(model,loaders[1],task,device)
        print(f'Epoch {epoch+1}: validation metric {metric}')
        if np.isfinite(metric) and metric>best:
            best=metric; best_epoch=epoch; torch.save(model.state_dict(),out/'best.pt')
        if best_epoch>=0 and epoch-best_epoch>=a.patience: break
    if best_epoch<0: raise RuntimeError('Undefined validation metric; no checkpoint selected')
    model.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True))
    metric,result=evaluate(model,loaders[2],task,device)
    torch.save(result,out/'test_predictions.pt'); print('Held-out test metric:',metric)
