"""Descriptive cumulative incidence only; not a trained competing-risk predictor."""
import argparse
from pathlib import Path
import pandas as pd
from .data import read_table
from .metrics import cumulative_incidence

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--manifest',required=True); p.add_argument('--cause',type=int,default=1); p.add_argument('--output',required=True); a=p.parse_args()
    d=read_table(a.manifest)
    if not {'patient_id','time_days','event_type'}<=set(d) or d.patient_id.duplicated().any() or (d.patient_id=='').any(): raise ValueError('Expected one row per patient, time_days and event_type')
    result=cumulative_incidence(d.time_days.astype(float),d.event_type.astype(float),a.cause); out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True); pd.DataFrame(result,columns=['time_days','cumulative_incidence']).to_csv(out,index=False)
