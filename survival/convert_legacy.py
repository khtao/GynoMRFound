"""Convert trusted legacy path/feat archives using an explicit volume-to-ID map."""
import argparse
from pathlib import Path
import torch
from .data import read_table


def convert(inputs, mapping, output, trusted_pickle=False):
    table=read_table(mapping)
    if not {'path','patient_id'}<=set(table) or table.empty or table.path.duplicated().any() or any(not x.strip() or x!=x.strip() for x in table.patient_id) or any(not x for x in table.path): raise ValueError('Map requires unique exact paths and canonical patient IDs')
    lookup=dict(zip(table.path,table.patient_id)); paths=[]; ids=[]; feats=[]; seen=set()
    for source in inputs:
        data=torch.load(source,map_location='cpu',weights_only=not trusted_pickle)
        if len(data['path'])!=len(data['feat']): raise ValueError('Mismatched path/feature counts')
        for path,feat in zip(data['path'],data['feat']):
            if path not in lookup: raise ValueError(f'Unmapped feature path: {path}')
            if path in seen: raise ValueError(f'Duplicate volume: {path}')
            seen.add(path); paths.append(path); ids.append(lookup[path]); feats.append(torch.as_tensor(feat).detach().float().reshape(-1))
    if set(lookup)!=seen: raise ValueError('Mapping includes paths absent from the feature archives')
    f=torch.stack(feats)
    if not torch.isfinite(f).all(): raise ValueError('Nonfinite features')
    out=Path(output); out.parent.mkdir(parents=True,exist_ok=True); torch.save({'path':paths,'patient_id':ids,'feat':f},out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--inputs',nargs='+',required=True); p.add_argument('--mapping',required=True); p.add_argument('--output',required=True); p.add_argument('--trusted-pickle',action='store_true',help='Only for locally trusted legacy archives; pickle may execute code.')
    a=p.parse_args(); convert(a.inputs,a.mapping,a.output,a.trusted_pickle)
