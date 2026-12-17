from common import *
from itertools import permutations
from sklearn.metrics import roc_auc_score
def diagnose():
    a=load('status_components')
    rank=[];crash=[];mapping=[]; gen=[];neutral=[]
    for u in units:
        d=inputs(u).merge(a[K+['reconstructed','mismatch']],on=K,validate='1:1')
        if u!='oof':
            t,e,names=fitdata(u)
            x=d.set_index(K).loc[pd.MultiIndex.from_frame(e[K])]
            for m in names:
                matches=[]
                for c in [m,'cvmean_'+m]:
                    if c in d and np.allclose(e['base_'+m],x[c],atol=1e-12,rtol=0):matches.append(c)
                assert matches,(u,m)
                mapping.append(dict(unit=u,method=m,matches='|'.join(matches),eval_rows=len(e)))
        for b,g in d.groupby('benchmark'):
            key=dict(unit=u,benchmark=b)
            for fam,j in g.groupby('model'):
                gen.append(dict(**key,generator=fam,rows=len(j),accuracy=j.label_full.mean(),rankef_mean=j.rankef_s42.mean(),
                    rankef_within_auc=roc_auc_score(j.label_full,j.rankef_s42) if j.label_full.nunique()==2 else np.nan))
            def mat(c):return g.pivot(index='task_id',columns='model',values=c)
            y=mat('label_full')
            for m in [c for c in g if c.startswith('rankef_s')]:
                v=mat(m)
                for i,j in permutations(gens,2):
                    z=(y[i]==1)&(y[j]==0)
                    f=(v[i]-v[j])[z]
                    rank.append(dict(**key,method=m,correct=i,incorrect=j,pairs=len(f),wins=(f>0).sum(),ties=(f==0).sum(),losses=(f<0).sum(),
                        concordance=((f>0).sum()+.5*(f==0).sum())/len(f) if len(f) else np.nan,mean_margin=f.mean()))
            for m in ['crash','prior_model_nc']:
                before=mat(m);after=(1-mat('reconstructed'))*(mat('prior_model') if m!='crash' else 1)
                def evaluate(v):
                    chosen=v.eq(v.max(axis=1),axis=0)
                    top=y.where(chosen).mean(axis=1)
                    pair=np.zeros(len(y));den=np.zeros(len(y))
                    for i,j in permutations(gens,2):
                        mask=(y[i]==1)&(y[j]==0)
                        den+=mask.to_numpy();pair+=(mask*((v[i]>v[j]).astype(float)+.5*(v[i]==v[j]))).to_numpy()
                    return np.array([roc_auc_score(y.values.ravel(),v.values.ravel()),(pair[den>0]/den[den>0]).mean(),top.mean()]),chosen
                f,c=evaluate(before);s,h=evaluate(after)
                for i,metric in enumerate(metrics):
                    crash.append(dict(**key,method=m,metric=metric,recorded=f[i],detector_only=s[i],difference=s[i]-f[i],
                        candidates_changed=g.mismatch.sum(),topsets_changed=(c!=h).any(axis=1).sum()))
    save(mapping,'source_map');save(rank,'rankef_pairs');save(gen,'rankef_by_generator')
    v=pd.DataFrame(crash)
    c=v.groupby(['unit','metric','method']).agg({**{k:'mean' for k in ['recorded','detector_only','difference']},'candidates_changed':'sum','topsets_changed':'sum'}).reset_index()
    save(pd.concat([v,c.assign(benchmark='MACRO')]),'detector_only')
if __name__=='__main__':diagnose()
