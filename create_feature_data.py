"""Frozen encoder extraction from an explicit volume manifest."""
import argparse
import importlib
from pathlib import Path
import json
import torch
import numpy as np
import pandas as pd
from checkpoints import DEFAULT_CHECKPOINT, read_state, load_gyno_encoder

BASELINE_MODELS = {
    'SwinUNETR': ('Swin_UNETR', 'SwinUNETR', 'model_swinvit.pt'),
    'RP3D_Diag': ('RP3D_Diag', 'RadNet', 'pytorch_model.bin'),
    'PRISM': ('PRISM', 'PRISM', 'PRISM.pt'),
    'UNETR': ('UNETR', 'UNETR', 'UNETR_model_best_acc.pth'),
    'BrainSegFounder': ('BrainSegFounder', 'BrainSegFounder', 'UK-Biobank/64-gpu-model_bestValRMSE.pt'),
    'ResNet50': ('ResNet50', 'ResNet50', 'resnet_50_23dataset.pth'),
}

def load_manifest(path, dir_root, label_keys='label', image_keys='path'):
    p = Path(path)
    if p.suffix.lower() in ('.csv', '.tsv'):
        rows = pd.read_csv(p, sep='\t' if p.suffix.lower()=='.tsv' else ',', dtype=str, keep_default_na=False).to_dict('records')
    elif p.suffix.lower() == '.xlsx':
        rows = pd.read_excel(p, dtype=str).fillna('').to_dict('records')
    elif p.suffix.lower() == '.json':
        rows = json.loads(p.read_text())
        if not isinstance(rows, list): raise ValueError('JSON must be an array of volume records')
    else:
        raise ValueError('Use CSV, TSV, XLSX or JSON records with patient_id and path')
    records, seen = [], set()
    for row in rows:
        path_value = row.get(image_keys) or row.get('image')
        pid = str(row.get('patient_id','')).strip()
        if not path_value or not pid: raise ValueError('Each volume requires path and patient_id')
        image = str((Path(dir_root)/str(path_value)).resolve())
        if image in seen: raise ValueError(f'Duplicate volume: {image}')
        seen.add(image)
        if not Path(image).is_file(): raise FileNotFoundError(image)
        records.append(dict(image=image,path=image,patient_id=pid,label=str(row.get(label_keys,''))))
    if not records: raise ValueError('Empty manifest')
    return records

def get_val_transforms(img_size=128, spacing=(2.,2.,1.5)):
    from monai.transforms import (LoadImage, EnsureChannelFirst, Spacing, ResizeWithPadOrCrop, NormalizeIntensity, Compose)
    return Compose([LoadImage(image_only=True), EnsureChannelFirst(), Spacing(spacing, mode='bilinear'), ResizeWithPadOrCrop((img_size,)*3), NormalizeIntensity()])

def build_model(model_name, checkpoint, img_size, patch_size, device):
    if model_name == 'GynoMRFound':
        from model.model_GynoMR import vit_base
        state=read_state(checkpoint or DEFAULT_CHECKPOINT)
        model=vit_base(patch_size=(patch_size,)*3,img_size=(img_size,)*3,clip_dim=768,classification=True,dropout_rate=0,n_outputs=27)
        return load_gyno_encoder(model,state).to(device).eval()
    folder, cls, filename=BASELINE_MODELS[model_name]
    state=read_state(checkpoint or str(Path('pretrained_models')/folder/filename))
    module=importlib.import_module(f'pretrained_models.{folder}.model')
    model=getattr(module,cls)()
    if model_name=='BrainSegFounder':
        state={k:v for k,v in state.items() if k.startswith('swinViT.')}
    elif model_name=='ResNet50':
        target=model.state_dict()
        state={k if k in target else 'net.'+k:v for k,v in state.items()}
    model.load_state_dict(state,strict=True)
    return model.to(device).eval()

def main(args):
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else torch.device(args.device)
    records=load_manifest(args.manifest,args.data_root,args.label_keys,args.image_keys)
    model=build_model(args.model_name,args.checkpoint,args.img_size,args.patch_size,device)
    transform=get_val_transforms(args.img_size,args.spacing)
    feats, logits = [], []
    from tqdm import tqdm
    with torch.inference_mode():
        for row in tqdm(records):
            x=transform(row['image'])
            if x.ndim!=4 or x.shape[0]!=1 or not torch.isfinite(x).all() or x.std()==0:
                raise ValueError(f'Invalid single-channel 3D MRI: {row["image"]}')
            x=x.unsqueeze(0).to(device)
            if args.model_name=='GynoMRFound':
                f,l=model.forward_both(x); logits.append(l.cpu())
            else: f=model.forward_feature(x)
            if f.ndim!=2 or f.shape[0]!=1 or not torch.isfinite(f).all(): raise ValueError('Invalid embedding')
            feats.append(f.cpu())
    out=dict(path=[r['path'] for r in records],patient_id=[r['patient_id'] for r in records],feat=torch.cat(feats),labels=[r['label'] for r in records],spacing=list(args.spacing), model_name=args.model_name)
    try: out['targets']=torch.tensor([int(r['label']) for r in records])
    except (ValueError, TypeError): pass
    if logits:
        out['attribute_logits']=torch.cat(logits); out['attribute_probabilities']=out['attribute_logits'].sigmoid()
    p=Path(args.output); p.parent.mkdir(parents=True,exist_ok=True); torch.save(out,p)
    print(f'Saved {len(records)} volumes to {p}')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True); p.add_argument('--data_root',default='.')
    p.add_argument('--label_keys',default='label'); p.add_argument('--image_keys',default='path')
    p.add_argument('--output',default='features/features.pt'); p.add_argument('--model_name',choices=['GynoMRFound',*BASELINE_MODELS],default='GynoMRFound')
    p.add_argument('--checkpoint'); p.add_argument('--device',default='auto'); p.add_argument('--img_size',type=int,default=128); p.add_argument('--patch_size',type=int,default=16)
    p.add_argument('--spacing',type=float,nargs=3,default=(2.,2.,1.5)); args=p.parse_args(); main(args)
