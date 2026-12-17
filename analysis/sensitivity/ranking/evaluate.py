"""Full candidate and pool evaluation with shared within-benchmark draws."""
from common import *
import subprocess,tempfile,warnings
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
warnings.filterwarnings('ignore',message='Mean of empty slice')
def block(u,section,pool,cohort,d,methods,comparisons):
    meta=dict(unit=u,analysis=section,pool=pool,cohort=cohort)
    rq=section=='augmentation'
    variants=section=='ICT'
    perf=[];effects=[];changes=[];rates=[];parts=[];counts=[];bench_changes=[]
    means={'ICT':['orig_s42','orig_s43','orig_s44'],'NoTrace':['notrace_s42','notrace_s43','notrace_s44'],
           'AllTests':['alltests_b510_s42','alltests_b384_s43','alltests_b384_s44']} if variants else {}
    if section=='standalone':
        means={'orig_mean':['orig_s42','orig_s43','orig_s44']}
    def report(bench,A,counts):
        key=dict(**meta,benchmark=bench)
        for m,v in A.items():
            for j,metric in enumerate(metrics):
                s=summary(v[:,j]); del s['p_raw']
                perf.append(dict(**key,method=m,metric=metric,**counts,**s))
        for a,b in comparisons:
            for j,metric in enumerate(metrics):
                delta=A[a][:,j]-A[b][:,j]
                s=summary(delta)
                if bench!='MACRO':s['p_raw']=np.nan
                elif s['estimate']==0:s['p_raw']=1.
                effects.append(dict(**key,method=a,baseline=b,metric=metric,**s))
    for bench,x in d.groupby('benchmark'):
        key=dict(**meta,benchmark=bench)
        x=x.sort_values(['task_id','model']).reset_index(drop=True)
        y=x.label_full.to_numpy(float)
        tasks,pid=np.unique(x.task_id,return_inverse=True)
        n=len(tasks)
        sizes=np.bincount(pid);pos=np.bincount(pid,weights=y)
        info=dict(tasks=n,candidates=len(x),mixed=int(((pos>0)&(pos<sizes)).sum()),oracle=(pos>0).mean())
        counts.append(info)
        W=np.vstack([np.ones((1,n),dtype='i'),weights(u,bench,n,cohort,rq)])
        A={};tops={};sets={}
        def compute(m):
            v=x[m].to_numpy(float)
            assert np.isfinite(v).all()
            arr,top,_,_=cluster(y,v,pid,W)
            maxima=np.full(n,-np.inf);np.maximum.at(maxima,pid,v)
            return m,arr,top,v==maxima[pid]
        with ThreadPoolExecutor(max_workers=4) as ex:
            for m,arr,top,mask in ex.map(compute,methods):
                A[m]=arr;tops[m]=top;sets[m]=mask
        if means:
            for m,seeds in means.items():A[m]=np.mean([A[c] for c in seeds],axis=0)
        if section in ('pools','standalone'):
            # Oracle top-1, and attainable improvement on the same paired tasks.
            oracle=(pos>0).astype(float)
            oracle_draws=W@oracle/n
            for m in A:
                A[m]=np.column_stack([A[m],oracle_draws,oracle_draws-A[m][:,2]])
            for gen in pools[pool]:
                k=x.model.eq(gen).to_numpy(); idx=pid[k]
                picked=sets['prior_model'][k]
                credit=picked/np.bincount(pid,weights=sets['prior_model'])[idx]
                miss=(y[k]==0)&(pos[idx]>0)
                rates.append(dict(**key,generator=gen,**info,eligible=k.sum(),correct=int(y[k].sum()),
                    correctness=y[k].mean() if k.any() else np.nan,prior_in_max=picked.sum(),prior_credit=credit.sum(),
                    prior_share=credit.sum()/n,wrong_with_alternative=int(miss.sum()),
                    missed_fraction=miss.mean() if k.any() else np.nan,wrong=int((y[k]==0).sum())))
        report(bench,A,info)
        if section in ('pools','standalone'):
            for m,v in A.items():
                for j,name in [(3,'oracle'),(4,'attainable')]:
                    s=summary(v[:,j]);del s['p_raw']
                    perf.append(dict(**key,method=m,metric=name,**info,**s))
        parts.append(A)
        if not means:
            for a,b in comparisons:
                delta=tops[a]-tops[b]
                changed=np.bincount(pid,weights=sets[a]^sets[b])>0
                stats=dict(changed=changed.sum(),improved=(delta>0).sum(),worsened=(delta<0).sum(),
                    neutral=(changed&(delta==0)).sum(),gained=delta.clip(min=0).sum(),lost=(-delta).clip(min=0).sum(),net=delta.sum())
                bench_changes.append(dict(benchmark=bench,method=a,baseline=b,tasks=n,**stats))
    count=pd.DataFrame(counts)
    macro={k:int(count[k].sum()) for k in ['tasks','mixed','candidates']}
    macro['oracle']=count.oracle.mean()
    agg={}
    for m in parts[0]:
        z=np.array([p[m] for p in parts])
        if rq:agg[m]=np.nanmean(z,axis=0)
        else:
            agg[m]=np.stack([z[np.isfinite(z[:,0,j]),:,j].mean(axis=0) if np.isfinite(z[:,0,j]).any() else np.full(N+1,np.nan) for j in range(z.shape[2])],axis=1)
        if section in ('pools','standalone'):
            for j,name in [(3,'oracle'),(4,'attainable')]:
                s=summary(agg[m][:,j]);del s['p_raw']
                perf.append(dict(**meta,benchmark='MACRO',method=m,metric=name,**macro,**s))
    report('MACRO',agg,macro)
    if bench_changes:
        df=pd.DataFrame(bench_changes)
        for (a,b),g in df.groupby(['method','baseline']):
            fields=list(stats)
            for _,row in g.iterrows():
                changes.append(dict(**meta,scale='count',**row.to_dict()))
            for scale,values in [('total',g[fields].sum()),('macro_rate',g[fields].div(g.tasks,axis=0).mean())]:
                changes.append(dict(**meta,scale=scale,benchmark='ALL',method=a,baseline=b,tasks=g.tasks.sum(),**values.to_dict()))
    return (perf,effects,changes,rates)
def run():
    out=[[] for _ in range(4)]
    def add(*args):
        print(*args[:4],flush=True)
        for dst,src in zip(out,block(*args)):dst.extend(src)
    for u in units:
        d=inputs(u)
        for pool,families in pools.items():
            x=d[d.model.isin(families)]
            for cohort,z in [('full',x),('recorded_nc',x[x.crashed==0]),('exposed_pass_nc',x[(x.crashed==0)&(x.exposed_pass_frac==1)])]:
                comp=[(a,b) for i,a in enumerate(panel) for b in controls[:min(i,3)]]
                add(u,'pools',pool,cohort,z,panel,comp)
        if u=='oof':
            methods=[m for m in d if m.startswith(('orig_s','notrace_s','alltests_b'))]
            add(u,'ICT','trio','full',d,methods,[('AllTests','ICT'),('NoTrace','ICT')])
        else:
            z=load('scores_'+u)
            methods=list(z.columns[len(K)+2:])
            comp=[]
            for m in methods:
                if '+' in m or m.startswith(('M4','M5')):
                    comp.append((m,'M3' if m.startswith(('M4','M5','M6')) else m.split('+')[0]))
                if m=='G' or m.startswith('G+'):
                    for alt in ['M2','M3']:comp.append((m,alt+m[1:]))
                if m[:2] in ('P1','P2'):comp.append((m,('G' if m[:2]=='P1' else 'M3')+m[2:]))
            add(u,'augmentation','trio','full',z,methods,comp)
    perf,eff,ch,rate=map(pd.DataFrame,out)
    save(perf,'performance');save(ch,'selection');save(rate,'generator')
    eff=bh(eff,['unit','analysis'])
    save(eff,'contrasts')
    h=eff[(eff.analysis=='augmentation')&(eff.benchmark=='MACRO')&eff.method.str.startswith('M3+orig_s')&(eff.baseline=='M3')].copy()
    for u,g in h.groupby('unit'):
        assert len(g)==9
        primary=g[g.metric!='top1']
        h.loc[primary.index,'holm_primary']=holm(primary.p_raw)
        h.loc[g.index,'holm_nine']=holm(g.p_raw)
    save(h,'holm')
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        os.environ['CLUSTER_LIB']=tmp+'/kernel.so'
        subprocess.run(['g++','-O3','-ffp-contract=off','-shared','-fPIC',str(ROOT/'analysis/metrics/cluster.cpp'),'-o',os.environ['CLUSTER_LIB']],check=True)
        run()
