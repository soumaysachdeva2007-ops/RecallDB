"""Offline hybrid recall scorer. Requires the dated event history, not browser counters."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .features import make_features
from .models import HalfLifeModel

GROUP = ['student_id','topic_id']
KEY = GROUP + ['day']
INITIAL = ['difficulty','solve_minutes','hints','confidence']
BASE = INITIAL + ['log_gap','previous_successes','previous_failures']
EXTRA = [c+'_avg' for c in INITIAL]
FULL = BASE + EXTRA + ['prior_residual']

def uncertain(p):
    p = np.asarray(p)
    return (p >= .42) & (p <= .58)

def features(events):
    """One example per review. Initial attempts on that day are excluded."""
    rows,_ = make_features(events)
    first = events.loc[events.review_no == 0].copy()
    first['n'] = 1
    daily = first.groupby(KEY)[INITIAL+['n']].sum()
    running = daily.groupby(level=[0,1]).cumsum().reset_index()
    lookup = first.set_index(['student_id','problem_id']).topic_id
    rows = rows.join(lookup,on=['student_id','problem_id'])
    f = pd.merge_asof(rows.sort_values('day',kind='stable'),running.sort_values('day'),
        on='day',by=GROUP,suffixes=('','_total'),allow_exact_matches=False)
    if f.n.isna().any() or (f.days_elapsed<=0).any():
        raise ValueError('Reviews must follow the initial solve by at least one day.')
    for c in INITIAL:
        f[c+'_avg']=f[c+'_total']/f.n
    f['log_gap']=np.log(f.days_elapsed)
    return f

def classifier(rows,columns):
    return make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(
        rows[columns],rows.remembered)

def add_history(rows,reference):
    """Compare earlier results with a fixed reference model. Exclude the entire current day."""
    error = rows.remembered - reference.predict_proba(rows[BASE])[:,1]
    totals = rows.assign(error=error).groupby(KEY).error.agg(['sum','size'])
    past = totals.groupby(level=[0,1]).cumsum() - totals
    # Shrink short histories toward zero with five neutral observations.
    past['prior_residual'] = past['sum']/(past['size']+5)
    return rows.join(past[['prior_residual']],on=KEY)

class Hybrid:
    def fit(self,events,cutoff=45):
        train=features(events.loc[events.day<cutoff])
        self.cutoff=cutoff
        self.hlr=HalfLifeModel().fit(train,train.remembered)
        self.reference=classifier(train,BASE)
        self.specialist=classifier(add_history(train,self.reference),FULL)
        return self

    def predict(self,history_rows):
        """Score prepared rows. No current labels enter either classifier."""
        p=self.hlr.predict_proba(history_rows)[:,1]
        q=p.copy()
        mask=uncertain(p)
        if mask.any():
            q[mask]=self.specialist.predict_proba(history_rows.loc[mask,FULL])[:,1]
        return p,q

    def replay(self,events):
        """Walk forward through a log, using earlier observed outcomes at each step."""
        rows=add_history(features(events),self.reference)
        test=rows.loc[rows.day>=self.cutoff].copy()
        p,q=self.predict(test)
        out=test[['student_id','problem_id','day','remembered']].copy()
        out['hlr']=p
        out['in_band']=uncertain(p)
        out['hybrid']=q
        return out
