"""Recompute all archived RQ1 metrics from candidate-keyed frozen scores."""
from pathlib import Path
import hashlib, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
ROOT=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT))
from analysis.metrics.cluster import cluster

K=['benchmark','model','task_id','sol_idx']
DRAWS=10_000
SEED=20261213

def manifest():
    return pd.read_csv(ROOT/'data/candidates/candidate_manifest.csv')

def task_metrics(y,score,tasks):
    frame=pd.DataFrame({'y':np.asarray(y,int),'s':np.asarray(score,float),'t':np.asarray(tasks)})
    pairs=[]; tops=[]
    for _,g in frame.groupby('t',sort=False):
        yy=g.y.to_numpy(); ss=g.s.to_numpy(); tops.append(float(yy[ss==ss.max()].mean()))
        credits=[]
        for i in range(len(g)):
            for j in range(i+1,len(g)):
                if yy[i]==yy[j]: continue
                credits.append(.5 if ss[i]==ss[j] else float((ss[i]>ss[j])==(yy[i]>yy[j])))
        if credits:pairs.append(float(np.mean(credits)))
    return float(np.mean(pairs)) if pairs else np.nan,float(np.mean(tops)) if tops else np.nan

def fit_lr(tr,te,status=False,noncrashing=False):
    fit=tr.loc[tr.crashed.eq(0)].copy() if noncrashing else tr
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    a=enc.fit_transform(fit[['model','benchmark']]);b=enc.transform(te[['model','benchmark']])
    if status:a=np.c_[a,fit.crashed.to_numpy(float)];b=np.c_[b,te.crashed.to_numpy(float)]
    model=LogisticRegression(C=1.,max_iter=1000,tol=1e-9).fit(a,fit.label_full.astype(int))
    return expit(model.decision_function(b))

def main():
    figure=[]
    out=ROOT/'results/generated/rq1';out.mkdir(parents=True,exist_ok=True)
    d=manifest(); point_rows=[];paired_rows=[];abs_rows=[];prior_checks=[];lr_checks=[];coverage=[]
    for unit in ['oof','fixed','external']:
        p=pd.read_csv(ROOT/f'data/predictions/{unit}_predictions.csv')
        if unit=='oof':pop=d[d.outer.ge(0)].copy()
        elif unit=='fixed':pop=d[d.split.eq('test')].copy()
        else:pop=d[d.benchmark.eq('LiveCodeBench')].copy()
        # Keyed one-to-one join is required; labels and predictions never align by row position.
        x=pop.merge(p,on=K,validate='one_to_one',sort=False)
        assert len(x)==len(pop)==len(p),f'{unit}: incompatible evaluation population'
        assert 'label_full' in x and x.label_full.notna().all()
        # If a saved evaluator score shares a field name with candidate metadata
        # (notably the no-code indicator), retain the score matrix's value here.
        for c in p.columns.intersection(pop.columns).difference(K):
            x[c]=x[c+'_y']
        if unit=='oof':
            # The OOF update uses fixed log-odds offsets, without any fitted score weights.
            for seed in (42,43,44):
                base=x.lr_status.to_numpy()
                offset=2*x[f'orig_s{seed}'].to_numpy()-1
                update=expit(np.log(base/(1-base))+offset)
                np.testing.assert_allclose(update,x[f'update_orig_s{seed}'],atol=1e-12,rtol=0)
        if unit=='oof': parts=[(int(k),g) for k,g in x.groupby('outer',sort=True)]
        else:parts=[(unit,x)]
        generated={m:np.full(len(x),np.nan) for m in ['prior_model','lr_identity','lr_status','lr_refitNC']}
        pos={k:i for i,k in enumerate(map(tuple,x[K].to_numpy()))}
        for part,te in parts:
            if unit=='oof':tr=d.loc[d[f'cv{part}'].eq('train')].copy()
            elif unit=='fixed':tr=d.loc[d.split.eq('train')].copy()
            else:tr=d.loc[d.benchmark.ne('LiveCodeBench')&d.split.eq('train')].copy()
            assert set(zip(tr.benchmark,tr.task_id)).isdisjoint(set(zip(te.benchmark,te.task_id)))
            pr=tr.groupby('model').label_full.mean()
            vals=te.model.map(pr).to_numpy(float)
            fitted={'prior_model':vals,'lr_identity':fit_lr(tr,te),'lr_status':fit_lr(tr,te,status=True),'lr_refitNC':fit_lr(tr,te,noncrashing=True)}
            if unit=='oof':
                pc=d.loc[d[f'cv{part}'].eq('train')].groupby('model').label_full.mean()
                pv=p.set_index(K).loc[pd.MultiIndex.from_frame(te[K]),'prior_model'].to_numpy(float)
                assert np.allclose(pv,te.model.map(pc),atol=1e-12,rtol=0)
            for m,arr in fitted.items():
                for key,v in zip(map(tuple,te[K].to_numpy()),arr):generated[m][pos[key]]=v
            prior_checks.append(dict(unit=unit,partition=part,training_candidates=len(tr),training_tasks=tr.task_id.nunique(),evaluation_candidates=len(te),evaluation_tasks=te.task_id.nunique(),task_disjoint=True))
            lr_checks.append(dict(unit=unit,partition=part,training_candidates=len(tr),evaluation_candidates=len(te),features='M2: generator+benchmark | M3: generator+benchmark+execution status | NC refit: generator+benchmark',status='refitted training-only'))
        for m,arr in generated.items():
            assert np.isfinite(arr).all();x[m]=arr
        methods=[c for c in p.columns if c not in K and c not in ['label_full']]
        for m in methods:
            s=pd.to_numeric(x[m],errors='coerce').to_numpy(float)
            coverage.append(dict(unit=unit,method=m,candidates=len(x),scored=int(np.isfinite(s).sum()),missing=int((~np.isfinite(s)).sum())))
        methods=list(dict.fromkeys(methods+list(generated)))
        for cohort,mask in [('full',np.ones(len(x),bool)),('recorded_nc',x.crashed.eq(0).to_numpy()),('exposed_pass_nc',(x.crashed.eq(0)&x.exposed_pass_frac.eq(1)).to_numpy())]:
            q=x.loc[mask].reset_index(drop=True)
            benches=sorted(q.benchmark.unique())
            bpoints={}; bdraws={}; method_extended=list(methods)
            for b in benches:
                z=q.loc[q.benchmark.eq(b)].reset_index(drop=True); y=z.label_full.to_numpy(int)
                _,pid=np.unique(z.task_id.astype(str),return_inverse=True);n=len(np.unique(pid))
                seed=int.from_bytes(hashlib.sha256(f'{SEED}|{unit}|{b}|{cohort}'.encode()).digest()[:8],'little')
                w=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=DRAWS).astype(np.int32)
                bpoints[b]={};bdraws[b]={}
                for m in methods:
                    if m not in z: continue
                    s=pd.to_numeric(z[m],errors='coerce').to_numpy(float)
                    if not np.isfinite(s).all():continue
                    auc=float(roc_auc_score(y,s)) if np.unique(y).size==2 else np.nan
                    pair,top=task_metrics(y,s,z.task_id)
                    one=cluster(y.astype(float),s,pid.astype(np.int32),np.ones((1,n),np.int32))[0][0]
                    assert np.allclose(one,[auc,pair,top],atol=1e-12,equal_nan=True)
                    draws=cluster(y.astype(float),s,pid.astype(np.int32),w)[0]
                    bpoints[b][m]=np.array([auc,pair,top]);bdraws[b][m]=draws
                    point_rows.append(dict(unit=unit,cohort=cohort,aggregation='benchmark',benchmark=b,method=m,auroc=auc,pair_accuracy=pair,top1=top,candidates=len(z),tasks=n,mixed_label_tasks=int((z.groupby('task_id').label_full.nunique()>1).sum())))
                # The manuscript's ICT-Eval summary is the arithmetic mean of
                # seed-specific metric values, not an ensemble of raw scores.
                seeds=[f'orig_s{s}' for s in (42,43,44)]
                if all(s in bpoints[b] for s in seeds):
                    bpoints[b]['orig_mean']=np.mean(np.stack([bpoints[b][s] for s in seeds]),axis=0)
                    bdraws[b]['orig_mean']=np.mean(np.stack([bdraws[b][s] for s in seeds]),axis=0)
                    method_extended.append('orig_mean')
                    v=bpoints[b]['orig_mean']
                    point_rows.append(dict(unit=unit,cohort=cohort,aggregation='benchmark',benchmark=b,method='orig_mean',auroc=v[0],pair_accuracy=v[1],top1=v[2],candidates=len(z),tasks=n,mixed_label_tasks=int((z.groupby('task_id').label_full.nunique()>1).sum())))
                update_seeds=[f'update_orig_s{s}' for s in (42,43,44)]
                if all(s in bpoints[b] for s in update_seeds):
                    bpoints[b]['update_orig_mean']=np.mean(np.stack([bpoints[b][s] for s in update_seeds]),axis=0)
                    bdraws[b]['update_orig_mean']=np.mean(np.stack([bdraws[b][s] for s in update_seeds]),axis=0)
                    method_extended.append('update_orig_mean')
                    v=bpoints[b]['update_orig_mean']
                    point_rows.append(dict(unit=unit,cohort=cohort,aggregation='benchmark',benchmark=b,method='update_orig_mean',auroc=v[0],pair_accuracy=v[1],top1=v[2],candidates=len(z),tasks=n,mixed_label_tasks=int((z.groupby('task_id').label_full.nunique()>1).sum())))
                if cohort=='full' and unit in ('oof','external'):
                    for m in ('crash','prior_model','prior_model_nc','orig_mean'):
                        for j,met in enumerate(['auroc','pair_accuracy','top1']):
                            lo,hi=np.nanquantile(bdraws[b][m][:,j],[.025,.975])
                            figure.append(dict(unit=unit,benchmark=b,method=m,metric=met,
                                estimate=bpoints[b][m][j],lo=lo,hi=hi))
            for m in dict.fromkeys(method_extended):
                ok=[b for b in benches if m in bpoints[b]]
                if not ok:continue
                pt=np.nanmean(np.stack([bpoints[b][m] for b in ok]),axis=0)
                ds=np.nanmean(np.stack([bdraws[b][m] for b in ok]),axis=0)
                point_rows.append(dict(unit=unit,cohort=cohort,aggregation='equal-benchmark',benchmark='MACRO',method=m,auroc=pt[0],pair_accuracy=pt[1],top1=pt[2],candidates=len(q),tasks=q.task_id.nunique(),mixed_label_tasks=int((q.groupby('task_id').label_full.nunique()>1).sum())))
                for j,met in enumerate(['auroc','pair_accuracy','top1']):
                    abs_rows.append(dict(unit=unit,cohort=cohort,aggregation='equal-benchmark',method=m,metric=met,estimate=pt[j],lo=np.nanquantile(ds[:,j],.025),hi=np.nanquantile(ds[:,j],.975),bootstrap_replicates=DRAWS))
            # Pooled AUROC and task-weighted pair/top-1 use one bootstrap over
            # the complete task population. This is distinct from equal-benchmark
            # macro aggregation and is reported as a sensitivity estimand.
            _,pid=np.unique(q.benchmark.astype(str)+'::'+q.task_id.astype(str),return_inverse=True)
            nt=len(np.unique(pid)); poolseed=SEED+{'oof':0,'fixed':1,'external':2}[unit]
            wp=np.random.default_rng(poolseed).multinomial(nt,np.full(nt,1/nt),size=DRAWS).astype(np.int32)
            poolpoints={};pooldraws={}
            for m in methods:
                if m not in q:continue
                s=pd.to_numeric(q[m],errors='coerce').to_numpy(float)
                if not np.isfinite(s).all():continue
                auc=float(roc_auc_score(q.label_full,s)) if q.label_full.nunique()==2 else np.nan
                pair,top=task_metrics(q.label_full,s,q.benchmark.astype(str)+'::'+q.task_id.astype(str))
                poolpoints[m]=np.array([auc,pair,top])
                pooldraws[m]=cluster(q.label_full.to_numpy(float),s,pid.astype(np.int32),wp)[0]
            seednames=[f'orig_s{s}' for s in (42,43,44)]
            if all(m in poolpoints for m in seednames):
                poolpoints['orig_mean']=np.mean(np.stack([poolpoints[m] for m in seednames]),axis=0)
                pooldraws['orig_mean']=np.mean(np.stack([pooldraws[m] for m in seednames]),axis=0)
            update_seeds=[f'update_orig_s{s}' for s in (42,43,44)]
            if all(m in poolpoints for m in update_seeds):
                poolpoints['update_orig_mean']=np.mean(np.stack([poolpoints[m] for m in update_seeds]),axis=0)
                pooldraws['update_orig_mean']=np.mean(np.stack([pooldraws[m] for m in update_seeds]),axis=0)
            for m,pt in poolpoints.items():
                point_rows.append(dict(unit=unit,cohort=cohort,aggregation='pooled/task-weighted',benchmark='POOLED',method=m,auroc=pt[0],pair_accuracy=pt[1],top1=pt[2],candidates=len(q),tasks=nt,mixed_label_tasks=int((q.groupby(['benchmark','task_id']).label_full.nunique()>1).sum())))
                for j,met in enumerate(['auroc','pair_accuracy','top1']):
                    ds=pooldraws[m][:,j]
                    abs_rows.append(dict(unit=unit,cohort=cohort,aggregation='pooled/task-weighted',method=m,metric=met,estimate=pt[j],lo=np.nanquantile(ds,.025),hi=np.nanquantile(ds,.975),bootstrap_replicates=DRAWS))
            for base in ['prior_model','prior_model_nc','lr_identity','lr_status']:
                if base not in bdraws[benches[0]]:continue
                for m in dict.fromkeys(method_extended):
                    if m==base:continue
                    diffs=[];points=[]
                    for b in benches:
                        if m not in bdraws[b] or base not in bdraws[b]:continue
                        delta=bdraws[b][m]-bdraws[b][base]
                        diffs.append(delta)
                        points.append(bpoints[b][m]-bpoints[b][base])
                        for j,metric in enumerate(['auroc','pair','top1']):
                            paired_rows.append(dict(unit=unit,cohort=cohort,benchmark=b,baseline=base,method=m,metric=metric,effect=points[-1][j],lo=np.nanquantile(delta[:,j],.025),hi=np.nanquantile(delta[:,j],.975),bootstrap_replicates=DRAWS))
                    if diffs:
                        dstack=np.stack(diffs,axis=0);pstack=np.stack(points,axis=0)
                        pt=np.nanmean(pstack,axis=0)
                        for j,metric in enumerate(['auroc','pair','top1']):
                            eligible=np.isfinite(pstack[:,j])
                            if not eligible.any(): continue
                            # The frozen primary paired-macro output uses the
                            # same benchmark set as the point contrast and
                            # retains only draws defined in every eligible
                            # benchmark. This matters for sparse mixed-label
                            # conditional cohorts.
                            sample=dstack[eligible,:,j]
                            valid=np.isfinite(sample).all(axis=0)
                            ds=sample[:,valid].mean(axis=0)
                            paired_rows.append(dict(unit=unit,cohort=cohort,benchmark='MACRO',baseline=base,method=m,metric=metric,effect=pt[j],lo=np.quantile(ds,.025),hi=np.quantile(ds,.975),bootstrap_replicates=DRAWS,valid_bootstrap_replicates=int(valid.sum())))
                    if m in pooldraws and base in pooldraws:
                        delta=pooldraws[m]-pooldraws[base];pt=poolpoints[m]-poolpoints[base]
                        for j,metric in enumerate(['auroc','pair','top1']):
                            paired_rows.append(dict(unit=unit,cohort=cohort,benchmark='POOLED',baseline=base,method=m,metric=metric,effect=pt[j],lo=np.nanquantile(delta[:,j],.025),hi=np.nanquantile(delta[:,j],.975),bootstrap_replicates=DRAWS))
    pd.DataFrame(figure).to_csv(out/'benchmark_intervals.csv',index=False)
    pd.DataFrame(point_rows).to_csv(out/'performance.csv',index=False)
    pd.DataFrame(abs_rows).to_csv(out/'absolute_intervals.csv',index=False)
    pd.DataFrame(paired_rows).to_csv(out/'paired_intervals.csv',index=False)
    pd.DataFrame(prior_checks).to_csv(out/'prior_fit_checks.csv',index=False)
    pd.DataFrame(lr_checks).to_csv(out/'logistic_fit_checks.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'score_coverage.csv',index=False)
    print(f'RQ1 generated: {len(point_rows):,} point rows, {len(paired_rows):,} paired rows')

if __name__=='__main__':main()
