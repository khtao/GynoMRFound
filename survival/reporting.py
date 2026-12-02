"""Export frozen-threshold KM, PH and development-based calibration artifacts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .metrics import (baseline, predict_risk, km, km_risk, step, logrank,
                      cox_diagnostic, bootstrap_ci, ipcw_brier)


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def development_state(r, y, endpoints, horizons):
    result={'threshold':float(np.median(r)), 'endpoints':{}}
    for i, ep in enumerate(endpoints):
        b=baseline(y[:,i,0],y[:,i,1],r); b['calibration_cuts']={}
        for h in horizons:
            p=predict_risk(b,r,h)
            if p is not None: b['calibration_cuts'][str(h)]=np.quantile(p,[1/3,2/3]).tolist()
        result['endpoints'][ep]=b
    return result


def report_split(out, ids, r, y, endpoints, state, horizons, n_boot, seed, plots=True):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    group=r>=state['threshold']; frame=pd.DataFrame({'patient_id':ids,'risk_score':r,'high_risk':group.astype(int)})
    summary={}; calibration=[]; curves=[]
    for i,ep in enumerate(endpoints):
        t,e=y[:,i,0],y[:,i,1]; frame[f'{ep}_time']=t; frame[f'{ep}_event']=e.astype(int)
        b=state['endpoints'][ep]; ph=cox_diagnostic(t,e,r); dump(out/f'{ep}_ph.json',ph)
        m=bootstrap_ci(t,e,r,n_boot,seed); m.update(n=len(t),events=int(e.sum()),censored=int(len(t)-e.sum()),threshold=state['threshold'],logrank_p=logrank(t,e,group),group_hr=cox_diagnostic(t,e,group.astype(float),False),ph={k:v for k,v in ph.items() if k not in ('event_times','residuals')},calibration=[])
        for label,mask in [('low',~group),('high',group)]:
            if not mask.any(): continue
            k=km(t[mask],e[mask]); curves.extend(pd.DataFrame(k).assign(endpoint=ep,group=label).to_dict('records'))
        if plots:
            fig,ax=plt.subplots(figsize=(6,4))
            for label,mask in [('Low risk',~group),('High risk',group)]:
                if not mask.any(): continue
                k=km(t[mask],e[mask]); line,=ax.step([0]+k['time'],[1]+k['survival'],where='post',label=f'{label} (n={mask.sum()})'); color=line.get_color()
                ax.plot([u for u,c in zip(k['time'],k['censored']) if c],[s for s,c in zip(k['survival'],k['censored']) if c],'|',color=color)
                ax.fill_between(k['time'],np.array(k['lower95'],float),np.array(k['upper95'],float),step='post',alpha=.15,color=color)
            ax.set(xlabel='Time (days)',ylabel=f'{ep} probability',ylim=(0,1.05)); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{ep}_km.png',dpi=150); plt.close(fig)
            if ph.get('status')=='ok':
                fig,ax=plt.subplots(figsize=(6,4)); ax.scatter(ph['event_times'],ph['residuals']); ax.axhline(0,ls='--'); ax.set(xlabel='Event time (days)',ylabel='Schoenfeld residual',title='Exploratory fixed-score PH diagnostic'); fig.tight_layout(); fig.savefig(out/f'{ep}_ph.png',dpi=150); plt.close(fig)
        for h in horizons:
            p=predict_risk(b,r,h)
            if p is None or max(t)<h:
                m['calibration'].append({'horizon_days':h,'status':'unsupported follow-up'}); continue
            frame[f'{ep}_risk_{h}d']=p
            m['calibration'].append({'horizon_days':h,'mean_predicted':float(p.mean()),'km_risk':km_risk(t,e,h),'ipcw_brier':ipcw_brier(t,e,p,h,b['censoring_km']),'at_risk':int((t>=h).sum()),'events_by_horizon':int(((t<=h)&(e==1)).sum())})
            cuts=b['calibration_cuts'][str(h)]; groups=np.searchsorted(cuts,p,side='right')
            points=[]
            for g in range(3):
                mask=groups==g
                if not mask.any(): continue
                observed=km_risk(t[mask],e[mask],h); row={'endpoint':ep,'horizon_days':h,'group':g+1,'n':int(mask.sum()),'at_risk':int((t[mask]>=h).sum()),'mean_predicted':float(p[mask].mean()),'km_risk':observed,'km_risk_ci_low':None,'km_risk_ci_high':None}
                if observed is not None:
                    k=km(t[mask],e[mask]); lo=step(k['time'],k['lower95'],h,None); hi=step(k['time'],k['upper95'],h,None)
                    if lo is not None and hi is not None: row.update(km_risk_ci_low=1-hi,km_risk_ci_high=1-lo)
                calibration.append(row); points.append(row)
            if plots:
                fig,ax=plt.subplots(figsize=(4.5,4.5)); ax.plot([0,1],[0,1],'--',color='gray')
                for row in points:
                    if row['km_risk'] is None: continue
                    ax.scatter(row['mean_predicted'],row['km_risk']); ax.annotate(f"n={row['n']}",(row['mean_predicted'],row['km_risk']),xytext=(4,4),textcoords='offset points')
                    if row['km_risk_ci_low'] is not None: ax.vlines(row['mean_predicted'],row['km_risk_ci_low'],row['km_risk_ci_high'])
                ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted event risk',ylabel='KM observed event risk',title=f'{ep}: {h} days'); fig.tight_layout(); fig.savefig(out/f'{ep}_calibration_{h}d.png',dpi=150); plt.close(fig)
        summary[ep]=m
    frame.to_csv(out/'predictions.csv',index=False); pd.DataFrame(curves).to_csv(out/'km_curves.csv',index=False); pd.DataFrame(calibration,columns=['endpoint','horizon_days','group','n','at_risk','mean_predicted','km_risk','km_risk_ci_low','km_risk_ci_high']).to_csv(out/'calibration_groups.csv',index=False); dump(out/'metrics.json',summary)
    return summary
