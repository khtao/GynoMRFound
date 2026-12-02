"""Evaluate a saved head on a new labeled cohort without refitting or threshold selection."""
import argparse
import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from rrt.rrt import RRTMIL
from .data import feature_index, SurvivalDataset, ENDPOINTS
from .train import collect
from .reporting import report_split


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('run','features','manifest','output'): p.add_argument('--'+k,required=True)
    p.add_argument('--device',default='cpu'); p.add_argument('--no-plots',action='store_true'); a=p.parse_args()
    root=Path(a.run); config=json.loads((root/'config.json').read_text()); state=json.loads((root/'development_state.json').read_text()); out=Path(a.output)
    if out.exists() and any(out.iterdir()): raise FileExistsError('Use an empty output directory')
    grouped,dim=feature_index(a.features)
    if dim!=config['model']['input_dim']: raise ValueError('Feature dimension does not match saved head')
    ds=SurvivalDataset(grouped,a.manifest,config['endpoint'],config['max_feat']); device=torch.device(a.device)
    # Refuse known development patients using original run prediction files.
    import pandas as pd
    for name in ('train','val'):
        known=set(pd.read_csv(root/name/'predictions.csv',dtype={'patient_id':str}).patient_id)
        if known & ds.ids: raise ValueError(f'Evaluation overlaps original {name} IDs')
    model=RRTMIL(**config['model']).to(device); model.load_state_dict(torch.load(root/'best.pt',map_location=device,weights_only=True),strict=True)
    ids,r,y=collect(model,DataLoader(ds,batch_size=config['batch_size'],shuffle=False),device)
    report_split(out,ids,r,y,ENDPOINTS[config['endpoint']],state,config['horizons'],config['bootstrap'],config['bootstrap_seed'],not a.no_plots)

if __name__=='__main__': main()
