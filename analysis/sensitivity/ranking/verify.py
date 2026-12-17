"""Independent raw-file verification. Uses neither common.py nor the fitted pipeline."""
from pathlib import Path
import numpy as np,pandas as pd,os,json,hashlib
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from verify_bootstrap import refdraw,key,values
repo=Path(__file__).resolve().parents[3]; R=Path(__file__).resolve().parents[3]/'results/generated/sensitivity/ranking'
def get(f):return pd.read_csv(repo/f,low_memory=False)
def table(n):return pd.read_csv(R/(n+'.csv'),float_precision='round_trip',low_memory=False)
def close(x,y,tol=1e-11):np.testing.assert_allclose(x,y,atol=tol,rtol=0,equal_nan=True)
K=['benchmark','model','task_id','sol_idx']
man=get('data/candidates/candidate_manifest.csv').set_index(K)
def pop(u):
    raw=get(f'data/predictions/{u}_predictions.csv').set_index(K)
    d=raw.join(man[['crashed','label_full','exposed_pass_frac','outer','split']],validate='1:1').reset_index()
    assert not d.label_full.isna().any()
    return d
def fitting(u):
    source=get('data/partitions/validation_scores.csv') if u=='fixed' else pop('oof')
    test=get(f'data/augmentation/predictions_{u}.csv')
    preds=table('scores_'+u).set_index(K).loc[pd.MultiIndex.from_frame(test[K])]
    fits=table('fits_'+u)
    assert set(source.task_id).isdisjoint(test.task_id)
    assert set(source.set_index(K).index)==set(man[man.split.eq('val') if u=='fixed' else man.outer.ge(0)].index)
    close(source.label_full,man.loc[pd.MultiIndex.from_frame(source[K]),'label_full'])
    close(preds.label_full,test.label_full)
    names={c[5:] for c in test if c.startswith('base_') and 'codescore' not in c}
    for parent in ('P1','P2','G','M2','M3'):
        assert set(fits.method[fits.method.str.startswith(parent+'+')].str.split('+').str[1])==names
    # Independent construction with one positive orientation per pair.
    groups=source.loc[source.label_full==1,['task_id']].reset_index().merge(
        source.loc[source.label_full==0,['task_id']].reset_index(),on='task_id')
    a,b=groups.index_x.values,groups.index_y.values
    w=1/groups.groupby('task_id').task_id.transform('size').to_numpy()
    assert fits.mixed_tasks.eq(groups.task_id.nunique()).all() and fits.discordant_pairs.eq(len(w)).all()
    assert fits.eval_tasks.eq(test.task_id.nunique()).all()
    errors=[]
    for row in fits.itertuples():
        parent,_,name=row.method.partition('+')
        rank=parent in ['P1','P2']
        def features(d,test_set):
            cols=[(d.model==g).values for g in sorted(source.model.unique())]
            if parent in ['M2','M3']:cols+=[(d.benchmark==g).values for g in sorted(source.benchmark.unique())]
            if parent in ['P2','M3']:cols.append(d.crashed.to_numpy())
            if name:
                v=d[('base_' if test_set else '')+name].values.copy()
                v[(v<0)|~np.isfinite(v)]=.5
                v=v.clip(.000001,.999999)
                cols.append(np.log(v/(1-v)))
            if not rank:cols.append(np.ones(len(d)))
            return np.column_stack(cols).astype(float)
        x=features(source,False);z=features(test,True)
        # Minimize sum softplus(-signed margin) + squared norm / 2 by Newton method.
        design=x[a]-x[b] if rank else x*(2*source.label_full.values[:,None]-1)
        weights=w if rank else np.ones(len(source))
        penalize=np.ones(x.shape[1]);penalize[-1]=int(rank)
        beta=np.zeros(x.shape[1])
        for it in range(60):
            p=expit(-design@beta)
            grad=penalize*beta-design.T@(p*weights)
            hess=np.diag(penalize)+(design.T*(weights*p*(1-p)))@design
            if abs(grad).max()<1e-8:break
            beta-=np.linalg.solve(hess,grad)
        assert abs(grad).max()<1e-7
        prediction=z@beta if rank else expit(z@beta)
        actual=preds[row.method].values
        err=np.max(np.abs(prediction-actual))
        # Verify optimum independently and check within-task ordering explicitly.
        idx=test.sort_values(['task_id','model']).index
        def order(v):
            s=v[idx].reshape(-1,3)
            return np.sign(s[:,:,None]-s[:,None,:])
        changed=(order(prediction)!=order(actual)).any(axis=(1,2)).sum()
        errors.append(dict(unit=u,method=row.method,max_error=err,ordering_changes=changed,gradient_max=abs(grad).max()))
    return errors
def judge(u):
    d=pop(u).sort_values(['task_id','model'])
    cells=table('judge_cells').query('unit==@u')
    check=table('judge_contrasts').query('unit==@u')
    count=0;store={}
    for bench,g in d.groupby('benchmark'):
        y=g.label_full.to_numpy().reshape(-1,3)
        families=g.model.values[:3]
        w=refdraw(len(y),key(u,bench,'full',False))
        diffs=[];order=[]
        for c in cells[cells.benchmark==bench].itertuples():
            # Directly enumerate ordered candidates using a separate mask for each rival.
            cols=[c.method.replace(c.family,f) for f in families]
            mat=g[cols].to_numpy().reshape(-1,3,3)
            i=list(families).index(c.family)
            nums=np.zeros((len(y),3));denom=np.zeros(len(y))
            for j in range(3):
                if j==i:continue
                ok=(y[:,i]==c.label)&(y[:,j]==c.label)
                nums[ok]+=mat[ok,i]-mat[ok,j]
                denom+=ok
            mask=denom>0
            assert mask.sum()==c.tasks and denom.sum()==c.comparisons
            nums[mask]/=denom[mask,None]
            raw=nums[:,i];control=np.delete(nums,i,axis=1).mean(axis=1)
            if mask.any():close(raw[mask].mean(),c.target_score-c.rival_score)
            diffs.append(np.c_[mask,raw,control,raw-control])
            order.append((c.method,c.label))
        total=w@np.hstack(diffs)
        for k,x in zip(order,np.hsplit(total,len(order))):
            arr=np.divide(x[:,1:],x[:,:1],out=np.full_like(x[:,1:],np.nan),where=x[:,:1]>0)
            store[k[0],k[1],bench]=arr
    for row in check.itertuples():
        vals=[x for (m,l,b),x in store.items() if m==row.method and l==row.label and np.isfinite(x[0,0])]
        x=store[row.method,row.label,row.benchmark] if row.benchmark!='MACRO' else (np.mean(vals,axis=0) if vals else np.full((10001,3),np.nan))
        j=['own_minus_rivals','other_judges_same_contrast','difference_in_differences'].index(row.measure)
        values(row,x[:,j].round(12));count+=1
    return count
def generators(u):
    d=pop(u)
    a=table('generator').query('unit==@u')
    for (pool,c,b),g in a.groupby(['pool','cohort','benchmark']):
        x=d[(d.benchmark==b)&d.model.isin(g.generator)]
        if c!='full':x=x[x.crashed.eq(0)]
        if c=='exposed_pass_nc':x=x[x.exposed_pass_frac.eq(1)]
        chosen=x.prior_model.eq(x.groupby('task_id').prior_model.transform('max'))
        best=x.groupby('task_id').label_full.transform('max')
        credit=chosen/ chosen.groupby(x.task_id).transform('sum')
        for r in g.itertuples():
            z=x.model.eq(r.generator)
            close([r.eligible,r.correct,r.prior_in_max,r.prior_credit,r.wrong_with_alternative,r.oracle],
             [z.sum(),x[z].label_full.sum(),chosen[z].sum(),credit[z].sum(),(best-x.label_full)[z].sum(),x.groupby('task_id').label_full.max().mean()])
    return len(a)
def corrections():
    counts={}
    for file in ['contrasts','judge_contrasts','standalone_pool_contrasts']:
        t=table(file);family=['unit','analysis'] if file!='judge_contrasts' else ['unit']
        assert t.p_raw.isna().equals(t.bh.isna())
        for k,x in t[t.p_raw.notna()].groupby(family):
            p=x.p_raw.values;v=p*len(p)/rankdata(p,method='max')
            idx=p.argsort()
            close(np.minimum.accumulate(v[idx[::-1]])[::-1].clip(max=1),x.bh.to_numpy()[idx])
            counts[str(k)]=len(p)
    h=table('holm')
    ref=get('results/reference/primary_rq3_paired_task_bootstrap_contrasts.csv').query("benchmark=='macro' and cohort=='full' and base=='M3'")
    for _,g in h.groupby('unit'):
        for k,sub in [('holm_nine',g),('holm_primary',g[g.metric!='top1'])]:
            p=sub.sort_values('p_raw')
            close(p[k],np.maximum.accumulate(p.p_raw.values*np.arange(len(p),0,-1)).clip(max=1))
    a=h.merge(ref,on=['unit','method','metric'],validate='1:1')
    assert len(a)==len(h)
    close(a.p_raw,a.p_boot)
    z=a.metric!='top1'
    close(a.holm_primary[z],a.p_adjusted[z])
    e=table('contrasts').query("analysis=='augmentation' and benchmark=='MACRO' and baseline=='M3' and method.str.startswith('M3+')",engine='python')
    b=e.merge(ref,on=['unit','method','metric'],validate='1:1')
    assert len(b)==len(e)
    for field in ['estimate','lo','hi']:close(b[field+'_x'],b[field+'_y'])
    return counts
def main():
    fits=fitting('fixed')+fitting('external')
    f=pd.DataFrame(fits)
    f.to_csv(R/'independent_fits.csv',index=False)
    print(f.nlargest(4,'max_error'),f.ordering_changes.sum(),flush=True)
    assert f.max_error.max()<1e-4 and f.ordering_changes.sum()==0
    result=dict(status='PASS',fits=len(f),max_error=float(f.max_error.max()),ordering_changes=int(f.ordering_changes.sum()),families=corrections(),
            generators=sum(generators(u) for u in ['oof','fixed','external']),judge_rows=sum(judge(u) for u in ['oof','fixed','external']))
    (R/'verification.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
