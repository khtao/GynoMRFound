"""Recompute OS discrimination/PH from submitted prediction tables, not MRI inference."""
import argparse
from pathlib import Path
import pandas as pd
from .metrics import bootstrap_ci, cox_diagnostic
from .reporting import dump


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--cc',required=True); p.add_argument('--ec',required=True); p.add_argument('--output',required=True); p.add_argument('--bootstrap',type=int,default=1000); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    if a.bootstrap<1: p.error('bootstrap must be positive')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); rows=[]
    for cohort,path in [('CC',a.cc),('EC',a.ec)]:
        d=pd.read_excel(path,sheet_name='Internal Test'); t,e,r=[d[k].to_numpy(float) for k in ('OS_Time','OS_Event','GynoMRFound')]
        ci=bootstrap_ci(t,e,r,a.bootstrap,a.seed); ph=cox_diagnostic(t,e,r)
        row={'cohort':cohort,'n_rows':len(t),'deaths':int(e.sum()),**ci,'hr_per_sd':ph.get('hr'),'hr_ci95':ph.get('hr_ci95'),'rho':ph.get('schoenfeld_spearman_rho'),'p_exploratory':ph.get('p_exploratory')}; rows.append(row); print(row)
    dump(out/'source_os_audit.json',{'scope':'Stored internal-test scores only; row bootstrap assumes independent patients. No development baseline, model inference, or independent calibration.','results':rows})
    pd.DataFrame(rows).to_csv(out/'source_os_audit.csv',index=False)

if __name__=='__main__': main()
