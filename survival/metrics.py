"""Patient-level survival metrics; higher score means higher hazard."""
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, spearmanr


def arrays(t, e, r):
    t, e, r = [np.asarray(x, dtype=float).reshape(-1) for x in (t,e,r)]
    if not len(t) or len(t)!=len(e) or len(t)!=len(r) or not all(np.isfinite(x).all() for x in (t,e,r)) or (t<0).any() or not np.isin(e,[0,1]).all():
        raise ValueError('Invalid survival arrays')
    return t,e,r


def concordance(t,e,r):
    t,e,r=arrays(t,e,r)
    # Earlier observed death vs later observation, or same-time censored subject.
    valid=(e[:,None]==1)&((t[:,None]<t[None,:])|((t[:,None]==t[None,:])&(e[None,:]==0)))
    n=int(valid.sum())
    if not n: return None
    return float(((r[:,None]>r[None,:])[valid].sum()+.5*(r[:,None]==r[None,:])[valid].sum())/n)


def bootstrap_ci(t,e,r,n_boot=1000,seed=42):
    t,e,r=arrays(t,e,r); rng=np.random.default_rng(seed); vals=[]
    for _ in range(n_boot):
        i=rng.integers(0,len(t),len(t)); c=concordance(t[i],e[i],r[i])
        if c is not None: vals.append(c)
    return {'c_index':concordance(t,e,r),'ci95':np.percentile(vals,[2.5,97.5]).tolist() if len(vals)>=2 else None,'valid_bootstraps':len(vals),'requested_bootstraps':n_boot,'seed':seed}


def km(t,e):
    t,e,_=arrays(t,e,np.zeros(len(t))); times=np.unique(t); s=1.; surv=[]; at=[]; deaths=[]; cens=[]; green=0.; lower=[]; upper=[]
    for u in times:
        n=int((t>=u).sum()); d=int(((t==u)&(e==1)).sum()); c=int(((t==u)&(e==0)).sum())
        s*=1-d/n
        if d and n>d: green+=d/(n*(n-d))
        if 0<s<1:
            z=np.log(-np.log(s)); se=np.sqrt(green)/abs(np.log(s)); lo=np.exp(-np.exp(z+1.96*se)); hi=np.exp(-np.exp(z-1.96*se))
        else: lo=hi=None
        surv.append(s); at.append(n); deaths.append(d); cens.append(c); lower.append(lo); upper.append(hi)
    return {'time':times.tolist(),'survival':surv,'at_risk':at,'events':deaths,'censored':cens,'lower95':lower,'upper95':upper}


def step(times, values, q, initial=0., left=False):
    i=np.searchsorted(times,q,side='left' if left else 'right')-1
    return initial if i<0 else values[i]


def km_risk(t,e,h):
    if not len(t) or max(t)<h: return None
    k=km(t,e); return float(1-step(k['time'],k['survival'],h,1.))


def baseline(t,e,r):
    t,e,r=arrays(t,e,r)
    if not e.sum(): raise ValueError('No development events for baseline')
    center=float(r.mean()); z=r-center; times=np.unique(t[e==1]); log_cum=-np.inf; logs=[]
    for u in times:
        d=((t==u)&(e==1)).sum(); log_cum=np.logaddexp(log_cum,np.log(d)-logsumexp(z[t>=u])); logs.append(float(log_cum))
    return {'center':center,'event_times':times.tolist(),'log_cumulative_hazard':logs,'max_followup':float(t.max()),'censoring_km':km(t,1-e)}


def predict_risk(b,r,h):
    if h>b['max_followup']: return None
    logh=step(b['event_times'],b['log_cumulative_hazard'],h,-np.inf)
    return -np.expm1(-np.exp(np.clip(logh+np.asarray(r)-b['center'],-745,700))) if np.isfinite(logh) else np.zeros(len(r))


def ipcw_brier(t,e,p,h,censor):
    t,e,p=arrays(t,e,p); terms=[]
    for ti,ei,pi in zip(t,e,p):
        if ti<=h and ei==1:
            g=step(censor['time'],censor['survival'],ti,1.,left=True); err=(1-pi)**2
        elif ti>h:
            g=step(censor['time'],censor['survival'],h,1.); err=pi**2
        else: terms.append(0.); continue
        if g<=1e-8: return None
        terms.append(err/g)
    return float(np.mean(terms))


def logrank(t,e,group):
    t,e,g=arrays(t,e,group); g=g.astype(bool)
    if not g.any() or g.all(): return None
    oe=var=0.
    for u in np.unique(t[e==1]):
        at=t>=u; n=at.sum(); n1=(at&g).sum(); death=(t==u)&(e==1); d=death.sum()
        oe+=(death&g).sum()-d*n1/n
        if n>1: var+=d*(n-d)*n1*(n-n1)/(n*n*(n-1))
    return float(chi2.sf(oe**2/var,1)) if var>0 else None


def cox_diagnostic(t,e,r,standardize=True):
    """Univariable Breslow Cox fit and exploratory unscaled Schoenfeld trend."""
    t,e,r=arrays(t,e,r); sd=r.std()
    if not e.sum() or sd==0: return {'status':'undefined: no events or constant score'}
    z=(r-r.mean())/sd if standardize else r
    events=np.where(e==1)[0]
    def nll(b):
        return sum(logsumexp(b*z[t>=t[i]])-b*z[i] for i in events)
    fit=minimize_scalar(nll,bounds=(-20,20),method='bounded')
    if not fit.success or abs(fit.x)>19.99: return {'status':'undefined: boundary/separation'}
    b=fit.x; residual=[]; info=0.
    for i in events:
        a=z[t>=t[i]]; w=np.exp(b*a-logsumexp(b*a)); m=np.dot(w,a); info+=np.dot(w,(a-m)**2); residual.append(float(z[i]-m))
    if info<=1e-12: return {'status':'undefined: singular information'}
    se=1/np.sqrt(info); rho,p=(None,None)
    if abs(b)+1.96*se>700: return {'status':'undefined: unstable confidence interval'}
    if len(events)>=3 and np.ptp(t[events])>0 and np.ptp(residual)>0:
        rho,p=spearmanr(t[events],residual); rho=float(rho) if np.isfinite(rho) else None; p=float(p) if np.isfinite(p) else None
    return {'status':'ok','beta':float(b),'hr':float(np.exp(b)),'hr_ci95':np.exp([b-1.96*se,b+1.96*se]).tolist(),'schoenfeld_spearman_rho':rho,'p_exploratory':p,'event_times':t[events].tolist(),'residuals':residual,'standardized':standardize}


def cumulative_incidence(t,event_type,cause=1):
    """Descriptive Aalen–Johansen for separately coded competing events (0=censor)."""
    t=np.asarray(t,float); e=np.asarray(event_type,float)
    if not len(t) or t.shape!=e.shape or not np.isfinite(t).all() or (t<0).any() or not np.isfinite(e).all() or (e<0).any() or (e!=np.floor(e)).any() or cause<=0: raise ValueError('Invalid competing-risk input')
    s=1.; cif=0.; out=[]
    for u in np.unique(t):
        n=(t>=u).sum(); d=((t==u)&(e>0)).sum(); dc=((t==u)&(e==cause)).sum(); cif+=s*dc/n; s*=1-d/n; out.append((float(u),float(cif)))
    return out
