"""Run from this directory with python benchmark_hybrid.py. No network or website changes."""
import numpy as np
import pandas as pd
from pathlib import Path
from recall.synthetic import generate
from recall.hybrid import Hybrid
from recall.models import evaluate

def summarize(rows,group):
    assert (rows.loc[~rows.in_band,'hlr']==rows.loc[~rows.in_band,'hybrid']).all()
    for scope,t in [('band',rows[rows.in_band]),('all',rows)]:
        y=t.remembered.to_numpy()
        for name in ['hlr','hybrid']:
            p=t[name].to_numpy()
            yield dict(group=group,scope=scope,model=name,n=len(y),correct=int(((p>=.5)==y).sum()),**evaluate(y,p))

if __name__=='__main__':
    dest=Path(__file__).resolve().parent / 'hybrid_results'
    dest.mkdir(exist_ok=True)
    original=generate(seed=42)[0]
    model=Hybrid().fit(original)
    demo=model.replay(original)
    demo.to_csv(dest/'original_predictions.csv',index=False)
    batches=[]
    for seed in range(1000,1050):
        batches.append(model.replay(generate(seed=seed)[0]).assign(seed=seed))
    fresh=pd.concat(batches,ignore_index=True)
    overall=pd.DataFrame([*summarize(demo,'original'),*summarize(fresh,'fresh')])
    overall.to_csv(dest/'metrics.csv',index=False)
    print(overall.to_string(index=False))
    individual=pd.DataFrame([r for seed,t in fresh.groupby('seed') for r in summarize(t,seed)])
    individual.to_csv(dest/'per_seed.csv',index=False)
    # Paired bootstrap samples whole simulations, preserving dependence within a student.
    rng=np.random.default_rng(7)
    lines=[]
    for scope in ['band','all']:
        tab=individual[individual.scope==scope].pivot(index='group',columns='model',values=['correct','n'])
        delta=(tab['correct']['hybrid']-tab['correct']['hlr']).to_numpy()
        n=tab['n']['hlr'].to_numpy()
        ids=rng.integers(0,len(n),(10000,len(n)))
        lo,hi=np.percentile(100*delta[ids].sum(1)/n[ids].sum(1),[2.5,97.5])
        lines.append(f'{scope}: {sum(delta>0)} wins, {sum(delta==0)} ties, {sum(delta<0)} losses; 95% paired seed bootstrap interval {lo:.2f} to {hi:.2f} percentage points')
    print(*lines,sep='\n')
    (dest/'intervals.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')
