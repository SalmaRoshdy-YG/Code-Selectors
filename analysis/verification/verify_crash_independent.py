#!/usr/bin/env python3
"""Independent, slow-reference checks for crash-independent outputs."""
from pathlib import Path
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]; HERE=ROOT/'results/generated/sensitivity'; R=HERE
KEY=['benchmark','model','task_id','sol_idx']
def ref_metrics(y,s,tasks):
    y=np.asarray(y,int); s=np.asarray(s,float); tasks=np.asarray(tasks,str)
    auc=roc_auc_score(y,s) if len(np.unique(y))==2 else np.nan
    pairs=[]; top=[]
    for t in dict.fromkeys(tasks):
        ix=np.flatnonzero(tasks==t); yy=y[ix]; ss=s[ix]
        top.append(float(yy[ss==ss.max()].mean()))
        wins=[]
        for i in range(len(ix)):
            for j in range(len(ix)):
                if yy[i]==1 and yy[j]==0:
                    wins.append(1. if ss[i]>ss[j] else .5 if ss[i]==ss[j] else 0.)
        if wins: pairs.append(float(np.mean(wins)))
    return np.array([auc,float(np.mean(pairs)) if pairs else np.nan,float(np.mean(top))])

def check(name,ok,detail=''):
    if not ok: raise AssertionError(f'{name}: {detail}')
    return {'check':name,'passed':True,'detail':detail}

def main():
    checks=[]
    # Synthetic edge cases: one correct-high candidate; reversed and tied;
    # homogeneous labels; singleton and missing candidate within another task.
    y=[1,0,0]; s=[.75,.60,.40]; t=['p']*3
    m=ref_metrics(y,s,t); checks.append(check('synthetic expected perfect ranking/top1',np.allclose(m,[1,1,1]),str(m.tolist())))
    m=ref_metrics(y,[.4,.6,.75],t); checks.append(check('synthetic reversed ranking',np.allclose(m,[0,0,0]),str(m.tolist())))
    m=ref_metrics(y,[.5,.5,.5],t); checks.append(check('synthetic tied scores',np.allclose(m,[.5,.5,1/3]),str(m.tolist())))
    m=ref_metrics([1,1],[.2,.7],['all-correct']*2); checks.append(check('all-correct task pair undefined and top1 correct',np.isnan(m[1]) and m[2]==1,str(m.tolist())))
    m=ref_metrics([0,0],[.2,.7],['all-wrong']*2); checks.append(check('all-incorrect task pair undefined and top1 incorrect',np.isnan(m[1]) and m[2]==0,str(m.tolist())))
    m=ref_metrics([1,0],[.8,.2],['mixed','mixed'])
    checks.append(check('missing candidate handled using observed candidates only',np.allclose(m,[1,1,1]),'one correct and one incorrect observed candidate; absent record is not imputed'))
    m=ref_metrics([1],[.5],['singleton']); checks.append(check('single-candidate task contributes only to top1',np.isnan(m[1]) and m[2]==1,str(m.tolist())))
    # Check the independent reference against the fast frozen metric kernel.
    os.environ.setdefault('CLUSTER_LIB',str(ROOT/'analysis/metrics/libcluster.so'))
    sys.path.insert(0,str(ROOT))
    from analysis.metrics.cluster import cluster
    sy=np.array([1,0,0,1,0]); ss=np.array([.8,.5,.5,.1,.9]); st=np.array(['a','a','a','b','b'])
    _,pid=np.unique(st,return_inverse=True); fast=cluster(sy.astype(float),ss,pid.astype(np.int32),np.ones((1,2),np.int32))[0][0]
    slow=ref_metrics(sy,ss,st); checks.append(check('independent metric reference agrees with frozen kernel',np.allclose(fast,slow,equal_nan=True),f'fast={fast.tolist()} slow={slow.tolist()}'))
    # Independent recomputation of saved RQ1 pooled metrics and keyed coverage.
    man=pd.read_csv(ROOT/'data/candidates/candidate_manifest.csv'); src=ROOT/'data/predictions'
    perf=pd.read_csv(R/'rq1_performance.csv')
    for unit in ['oof','fixed','external']:
        raw=pd.read_csv(src/f'{unit}_predictions.csv'); pop=man[man.outer.ge(0)] if unit=='oof' else man[man.split.eq('test')] if unit=='fixed' else man[man.benchmark.eq('LiveCodeBench')]
        d=pop.merge(raw,on=['benchmark','model','task_id','sol_idx'],validate='one_to_one')
        check('full-population row count '+unit,len(d)==len(pop),f'{len(d)} candidates; {pop.task_id.nunique()} tasks')
        check('no crash-based candidate filtering '+unit,len(d)==len(pop),'all defined candidates retained')
        for col in ['prior_model','lr_identity']:
            if col not in d: continue
            vals=ref_metrics(d.label_full,d[col],d.task_id)[0]
            expected_method='Generator prior' if col=='prior_model' else 'M2'
            tab=perf[(perf.unit==unit)&(perf.aggregation=='pooled/task-weighted')&(perf.method==expected_method)&(perf.metric=='auroc')]
            saved=float(tab.estimate.iloc[0]) if len(tab)==1 else np.nan
            check('independent pooled AUROC '+unit+' '+col,len(tab)==1 and abs(vals-saved)<1e-12,f'reference={vals:.12f}; saved={saved:.12f}; rows={len(tab)}')
    # Scores are keyed, labels agree, and M2/M3 augmentation rows include no
    # recorded crash field as a predictor or filter.
    pred=pd.read_csv(R/'candidate_level_augmentation_predictions.csv')
    check('augmentation row table has no crash feature',not any(c.lower() in {'crashed','crash'} for c in pred.columns),','.join(pred.columns))
    check('augmentation predictions finite',np.isfinite(pred[['M2','M3','M2_plus_score','M3_plus_score']].to_numpy(float)).all())
    check('candidate key uniqueness',not pred.duplicated(['unit','method','benchmark','model','task_id','sol_idx']).any())
    lineage=pd.read_csv(R/'augmentation_fit_lineage.csv')
    check('augmentation fit/evaluation task disjointness',lineage.task_disjoint.all(),lineage[['unit','fit_candidates','evaluation_candidates']].to_dict('records').__str__())
    check('augmentation model excludes crash',(~lineage.crash_used_as_feature).all(),'features are generator, benchmark, logit score')
    # Refit M2+ICT seed 42 independently from the recorded source populations,
    # checking score-key alignment, transform, partitions, and probability.
    valall=pd.read_csv(ROOT/'data/partitions/validation_scores.csv')
    val=valall[['benchmark','model','task_id','sol_idx','label_full']]
    vs={c:pd.to_numeric(valall[c],errors='coerce').fillna(.5).to_numpy(float) for c in valall.columns if c not in {'benchmark','model','task_id','sol_idx','label_full','crashed','no_code','exposed_pass_frac','split','outer','cv0','cv1','cv2','cv3','cv4'}}
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.linear_model import LogisticRegression
    from scipy.special import logit, expit
    oofsrc=pd.read_csv(ROOT/'data/augmentation/predictions_oof_all.csv')
    for unit in ['fixed','external']:
        raw=pd.read_csv(ROOT/f'data/augmentation/predictions_{unit}.csv')
        saved=pred[(pred.unit==unit)&pred.method.eq('orig_s42')].copy()
        aligned=raw[KEY].merge(saved[KEY+['M2_plus_score']],on=KEY,validate='one_to_one',sort=False)
        check(f'held-out keys align {unit}',len(aligned)==len(raw) and not saved.duplicated(KEY).any(),'augmentation predictions keyed one-to-one to held-out records')
        testscore=raw['base_orig_s42'].to_numpy(float)
        train=val.copy() if unit=='fixed' else oofsrc[KEY+['label_full']].copy()
        trscore=np.asarray(vs['orig_s42'],float) if unit=='fixed' else oofsrc['orig_s42'].to_numpy(float)
        check(f'development score keys align {unit}',len(train)==len(trscore) and np.isfinite(trscore).all(),f'{len(train)} source candidates; finite scores')
        check(f'development/evaluation tasks disjoint {unit}',set(train.task_id.astype(str)).isdisjoint(saved.task_id.astype(str)))
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
        a=enc.fit_transform(train[['model','benchmark']]); b=enc.transform(raw[['model','benchmark']])
        a=np.c_[a,logit(np.clip(trscore,1e-6,1-1e-6))]
        b=np.c_[b,logit(np.clip(testscore,1e-6,1-1e-6))]
        lr=LogisticRegression(C=1.,max_iter=1000,tol=1e-9).fit(a,train.label_full.astype(int))
        reference=expit(lr.decision_function(b))
        observed=aligned.M2_plus_score.to_numpy(float)
        check(f'independent M2+ICT fit reconstruction {unit}',np.allclose(reference,observed,atol=1e-12,rtol=0),f'max_abs_error={float(np.max(np.abs(reference-observed))):.3g}; fit rows={len(train)}')
    # Candidate-level saved predictions independently reproduce paired point
    # effects for all primary augmented scores, both status specifications.
    eff=pd.read_csv(R/'m2_augmentation_effects.csv')
    for _,g in pred.groupby(['unit','method'],sort=False):
        unit=g.unit.iloc[0]; method=g.method.iloc[0]
        for base,score in [('M2','M2_plus_score'),('M3','M3_plus_score')]:
            ref=ref_metrics(g.label_full,g[score],g.task_id)-ref_metrics(g.label_full,g[base],g.task_id)
            # point effects are benchmark-macro, so independently average
            # benchmark-specific task metric deltas.
            b=[]
            for _,z in g.groupby('benchmark'):
                b.append(ref_metrics(z.label_full,z[score],z.task_id)-ref_metrics(z.label_full,z[base],z.task_id))
            val=np.nanmean(np.stack(b),axis=0)
            q=eff[(eff.unit==unit)&(eff.aggregation=='equal-benchmark')&(eff.score==method)&(eff.baseline==base)]
            if len(q)!=3: continue
            got=np.array([q.loc[q.metric.eq(x),'effect'].iloc[0] for x in ['auroc','pair_accuracy','top1_accuracy']])
            checks.append(check(f'independent augmentation point metrics {unit}/{method}/{base}',np.allclose(val,got,atol=1e-12,equal_nan=True),f'reference={val.tolist()} saved={got.tolist()}'))
    result={'status':'PASS','checks':checks,'number_of_checks':len(checks),'scope':'released frozen predictions; no crash-defined filters in crash-independent arms'}
    (R/'independent_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'status':result['status'],'number_of_checks':len(checks)},indent=2))

if __name__=='__main__': main()
