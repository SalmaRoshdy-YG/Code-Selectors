"""Read-only frozen inputs. No candidate code is loaded."""
from pathlib import Path
import sys, os, hashlib, json
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import false_discovery_control
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2].resolve()
OUT=ROOT/'results/generated/sensitivity/ranking'
OUT.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(ROOT))
from analysis.metrics.cluster import cluster
K=['benchmark','model','task_id','sol_idx']
units=['oof','fixed','external']
gens=['DeepSeek','Qwen','Llama']
pools={'trio':gens,'DQ':gens[:2],'DL':gens[::2],'QL':gens[1:]}
controls=['prior_model','crash','prior_model_nc']
six=['orig_s42','notrace_s42','lever_s42','openia_s42','rankef_s42','diting_1p5b']
judges=[f'{p}_{g}{c}' for p in ('codejudge','icescore','vanilla') for g in gens for c in ('','_inputs','_trace')]
panel=controls+six+judges
metrics=['auc','macro_pair','top1']
N=10000
def read(f):
    return pd.read_csv(ROOT/f,low_memory=False)
def save(x,f):
    pd.DataFrame(x).to_csv(OUT/(f+'.csv'),index=False)
def load(f):
    return pd.read_csv(OUT/(f+'.csv'),float_precision='round_trip',low_memory=False)
man=read('data/candidates/candidate_manifest.csv')
def inputs(u):
    d=man[{'oof':man.outer.ge(0),'fixed':man.split.eq('test'),'external':man.benchmark.eq('LiveCodeBench')}[u]]
    p=read(f'data/predictions/{u}_predictions.csv')
    x=d.merge(p,on=K,validate='1:1',suffixes=('','_score'))
    assert len(x)==len(p)==len(d) and x.groupby('task_id').model.nunique().eq(3).all()
    assert np.array_equal(x.crash,1-x.crashed) and np.allclose(x.prior_model_nc,x.prior_model*x.crash,rtol=0,atol=1e-14)
    for k,g in x.groupby('outer' if u=='oof' else 'split'):
        tr=man[man[f'cv{k}' if u=='oof' else 'split']=='train']
        assert set(tr.task_id).isdisjoint(g.task_id)
        assert np.allclose(g.prior_model,g.model.map(tr.groupby('model').label_full.mean()),atol=1e-14,rtol=0)
    return x
def fitdata(u):
    assert u in ('fixed','external')
    train=read('data/partitions/validation_scores.csv') if u=='fixed' else inputs('oof')
    test=read(f'data/augmentation/predictions_{u}.csv')
    for frame,subset in [(train,man[man.split=='val'] if u=='fixed' else man[man.outer>=0]),(test,inputs(u))]:
        a=frame.set_index(K).sort_index()
        b=subset.set_index(K).sort_index()
        assert a.index.is_unique and a.index.equals(b.index) and np.array_equal(a[['crashed','label_full']],b[['crashed','label_full']])
    names=sorted(c[5:] for c in test if c.startswith('base_') and not c.startswith('base_codescore_') and c[5:] in train)
    assert (len(train),len(test),len(names))==((498,507,47) if u=='fixed' else (5010,1833,42))
    assert set(train.task_id).isdisjoint(test.task_id)
    return train,test,names
def score(d,m):
    v=d[m].to_numpy(float)
    return logit(np.clip(np.where((v<0)|~np.isfinite(v),.5,v),1e-6,1-1e-6))
def weights(u,b,n,cohort='full',rq3=False):
    key=f'rq3-v1|{u}|{cohort}|{b}' if rq3 else f'20261213|{u}|{b}|{cohort}'
    seed=int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little')
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=N).astype('i')
def summary(x):
    z=x[1:][np.isfinite(x[1:])]
    lo,hi=np.quantile(z,[.025,.975]) if len(z) else (np.nan,np.nan)
    p=min(1.,2*(min((z<=0).sum(),(z>=0).sum())+1)/(len(z)+1)) if len(z) and np.isfinite(x[0]) else np.nan
    return dict(estimate=x[0],lo=lo,hi=hi,valid_draws=len(z),p_raw=p)
def bh(df,cols):
    df['bh']=np.nan
    for _,g in df[df.p_raw.notna()].groupby(cols):
        df.loc[g.index,'bh']=false_discovery_control(g.p_raw)
    return df
def holm(p):
    order=np.argsort(p)
    out=np.zeros(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(len(p),0,-1)))
    return out
