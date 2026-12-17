"""Do not import production analysis functions or kernel."""
from pathlib import Path
import os,ctypes,hashlib,subprocess,tempfile,json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,numpy as np
from numpy.ctypeslib import ndpointer
import warnings
warnings.filterwarnings('ignore',message='Mean of empty slice')
base=Path(__file__).resolve().parents[3]
R=Path(__file__).resolve().parents[3]/'results/generated/sensitivity/ranking'
def data(n):return pd.read_csv(R/(n+'.csv'),float_precision='round_trip')
def raw(n):return pd.read_csv(base/'data'/n)
def equal(a,b):
    np.testing.assert_allclose(a,b,atol=2e-12,rtol=0,equal_nan=True)
def key(u,bench,c,rq):
    s=('rq3-v1',u,c,bench) if rq else ('20261213',u,bench,c)
    return int(hashlib.sha256('|'.join(s).encode()).digest()[0:8][::-1].hex(),16)
def refdraw(n,k):
    return np.vstack([np.ones(n),np.random.default_rng(k).multinomial(n,[1/n]*n,10000)]).astype(np.int32)
def values(row,x):
    y=x[1:];y=y[~np.isnan(y)]
    assert len(y)==row.valid_draws
    equal(row.estimate,x[0])
    if len(y):
        equal([row.lo,row.hi],np.percentile(y,[2.5,97.5]))
        if hasattr(row,'p_raw') and row.benchmark=='MACRO' and np.isfinite(row.p_raw):
            p=2*(len(y)-max((y>0).sum(),(y<0).sum())+1)/(len(y)+1)
            equal(row.p_raw,1 if x[0]==0 else min(1,p))
    else:assert np.isnan(row.lo) and np.isnan(row.hi)
def verify(lib):
    f=ctypes.CDLL(lib).ref
    i=ndpointer(dtype=np.int32,flags='C_CONTIGUOUS');d=ndpointer(dtype=float,flags='C_CONTIGUOUS')
    f.argtypes=[ctypes.c_int]*3+[i,i,d,i,d];f.restype=None
    results=data('performance');contrasts=data('contrasts');sel=data('selection')
    results=pd.concat([results,data('standalone_pool_performance')],ignore_index=True)
    contrasts=pd.concat([contrasts,data('standalone_pool_contrasts')],ignore_index=True)
    factors=['unit','analysis','pool','cohort']
    ce=dict(list(contrasts.groupby(factors))); ss=dict(list(sel.groupby(factors)))
    mm=['auc','macro_pair','top1','oracle','attainable']
    keys=['benchmark','task_id','model','sol_idx']
    manifest=raw('candidates/candidate_manifest.csv')
    seen=[0,0,0]
    for group,tab in results.groupby(factors):
        u,an,pool,cohort=group
        print(group,flush=True);rq=an=='augmentation'
        if rq:frame=data('scores_'+u)
        else:
            frame=raw(f'predictions/{u}_predictions.csv').merge(manifest[keys+['label_full','crashed','exposed_pass_frac']],on=keys,validate='1:1')
            if pool!='trio':frame=frame[frame.model.str[0].isin(list(pool))]
            if cohort!='full':frame=frame[frame.crashed==0]
            if cohort=='exposed_pass_nc':frame=frame[frame.exposed_pass_frac==1]
        methods=set(tab.method)-{'NoTrace','ICT','AllTests'}
        if an=='standalone':
            methods.remove('orig_mean')
            methods.update(['orig_s42','orig_s43','orig_s44'])
        allv={};changes={}
        for bench,x in frame.groupby('benchmark'):
            x=x.sort_values('task_id',kind='stable')
            pid=np.ascontiguousarray(pd.factorize(x.task_id)[0],dtype='i')
            y=x.label_full.to_numpy(dtype='i').copy();n=int(pid.max())+1
            w=refdraw(n,key(u,bench,cohort,rq))
            correct=np.bincount(pid,weights=y)
            mixed=((correct>0)&(correct<np.bincount(pid))).sum()
            oracle=w@(correct>0).astype(float)/n
            sets={};tops={};matrix={}
            def single(m):
                v=x[m].to_numpy(float).copy()
                out=np.empty((len(w),3))
                f(len(y),n,len(w),pid,y,v,w,out)
                head=np.r_[0,1+np.flatnonzero(np.diff(pid))]
                chosen=v==np.maximum.reduceat(v,head)[pid]
                top=np.add.reduceat(y*chosen,head)/np.add.reduceat(chosen,head)
                return m,np.c_[out,oracle,oracle-out[:,2]],chosen,top
            with ThreadPoolExecutor(4) as ex:
                for m,vals,chosen,top in ex.map(single,methods):
                    matrix[m]=vals;sets[m]=chosen;tops[m]=top
            if an=='standalone':
                matrix['orig_mean']=sum(matrix[f'orig_s{i}'] for i in (42,43,44))/3
            elif an=='ICT':
                for name,prefix in [('NoTrace','notrace'),('ICT','orig'),('AllTests','alltests')]:
                    seeds=sorted(m for m in methods if m.startswith(prefix))
                    assert len(seeds)==3
                    matrix[name]=sum(matrix[m] for m in seeds)/3
            else:
                for row in ss[group].query('benchmark==@bench').itertuples():
                    a,b=row.method,row.baseline
                    v=tops[a]-tops[b]
                    change=np.unique(pid[sets[a]!=sets[b]]).size
                    stat=np.array([change,(v>0).sum(),(v<0).sum(),change-np.count_nonzero(v),v[v>0].sum(),-v[v<0].sum(),v.sum()])
                    equal(stat,row[-7:]);changes.setdefault((a,b),[]).append((n,stat));seen[2]+=1
            allv[bench]=matrix
            t=tab[tab.benchmark==bench]
            assert t.tasks.eq(n).all() and t.mixed.eq(mixed).all() and t.candidates.eq(len(y)).all()
        macro={}
        for m in tab.method.unique():
            v=np.stack([q[m] for q in allv.values()])
            if not rq:
                for j in range(5):
                    a=v[np.isfinite(v[:,0,j]),:,j]
                    v[:,:,j]=a.mean(0) if len(a) else np.nan
            macro[m]=np.nanmean(v,axis=0) if rq else v[0]
        allv['MACRO']=macro
        for row in tab.itertuples():
            values(row,allv[row.benchmark][row.method][:,mm.index(row.metric)]);seen[0]+=1
        for row in ce[group].itertuples():
            mat=allv[row.benchmark]
            values(row,(mat[row.method]-mat[row.baseline])[:,mm.index(row.metric)]);seen[1]+=1
        if an not in ('ICT','standalone'):
            for row in ss[group].query("benchmark=='ALL'").itertuples():
                cells=changes[row.method,row.baseline]
                total=sum(s for n,s in cells) if row.scale=='total' else np.mean([s/n for n,s in cells],axis=0)
                equal(total,row[-7:]);seen[2]+=1
    assert seen==list(map(len,[results,contrasts,sel]))
    (R/'verification_bootstrap.json').write_text(json.dumps(dict(status='PASS',performance_rows=seen[0],paired_rows=seen[1],selection_rows=seen[2],replicates=10000),indent=2))
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as path:
        lib=path+'/ref.so'
        subprocess.run(['g++','-shared','-fPIC','-O3','-ffp-contract=off',str(Path(__file__).with_name('reference.cpp')),'-o',lib],check=True)
        verify(lib)
