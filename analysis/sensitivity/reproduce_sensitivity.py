#!/usr/bin/env python3
"""Crash-independent analyses over the package's released frozen predictions."""
from pathlib import Path
import os, sys, json, hashlib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]
HERE=Path('results/generated/sensitivity')
RQ1=Path('data/predictions')
RQ3=Path('data/augmentation')
MAN=Path('data/candidates/candidate_manifest.csv')
KEY=['benchmark','model','task_id','sol_idx']
METRICS=['auroc','pair_accuracy','top1_accuracy']
DRAWS=10000
EPS=1e-6
SEED_RULE='sha256(crash-independent-v1|unit|benchmark)'
os.environ.setdefault('CLUSTER_LIB',str(ROOT/'analysis/metrics/libcluster.so'))
sys.path.insert(0,str(ROOT))
from analysis.metrics.cluster import cluster

def fdr_bh(p):
    p=np.asarray(p,float); out=np.full(len(p),np.nan); good=np.flatnonzero(np.isfinite(p))
    if not len(good): return out
    order=good[np.argsort(p[good])]; vals=p[order]*len(order)/np.arange(1,len(order)+1)
    vals=np.minimum.accumulate(vals[::-1])[::-1]; out[order]=np.minimum(vals,1); return out

def centered_boot_p(draws, estimate):
    """Two-sided centered bootstrap test; avoids false tiny p for exact ties."""
    x=np.asarray(draws,float); x=x[np.isfinite(x)]
    if not len(x): return np.nan
    null=x-float(estimate)
    return min(1.,(int(np.sum(np.abs(null)>=abs(float(estimate))))+1)/(len(null)+1))

def enc_fit(train,test,score_tr=None,score_te=None,status=False):
    cats=['model','benchmark']; a=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    x=a.fit_transform(train[cats]); z=a.transform(test[cats])
    if status:
        x=np.c_[x,train.crashed.to_numpy(float)]; z=np.c_[z,test.crashed.to_numpy(float)]
    if score_tr is not None:
        x=np.c_[x,logit(np.clip(np.asarray(score_tr,float),EPS,1-EPS))]
        z=np.c_[z,logit(np.clip(np.asarray(score_te,float),EPS,1-EPS))]
    clf=LogisticRegression(C=1.,max_iter=1000,tol=1e-9).fit(x,train.label_full.astype(int))
    if max(clf.n_iter_)>=1000: raise RuntimeError('logistic fit did not converge')
    return expit(clf.decision_function(z))

def sha_seed(*x):
    h=hashlib.sha256(('crash-independent-v1|'+'|'.join(map(str,x))).encode()).digest()
    return int.from_bytes(h[:8],'little')

def metric_vec(d,s):
    y=d.label_full.to_numpy(int); tasks=d.task_id.astype(str).to_numpy()
    pid, names=pd.factorize(d.benchmark.astype(str)+'::'+tasks,sort=True)
    n=len(names); w=np.ones((1,n),np.int32)
    vals=cluster(y.astype(float),np.asarray(s,float),pid.astype(np.int32),w)[0][0]
    return vals

def boot_bench(d, score_list, unit, bench, tag='all-scores'):
    """Shared task-cluster bootstrap draws for candidate score vectors."""
    q=d.loc[d.benchmark.eq(bench)].reset_index(drop=True)
    y=q.label_full.to_numpy(float); tasks=q.task_id.astype(str).to_numpy()
    _,pid=np.unique(tasks,return_inverse=True); nt=int(pid.max()+1)
    rng=np.random.default_rng(sha_seed(unit,bench,tag))
    weights=rng.multinomial(nt,np.full(nt,1/nt),size=DRAWS).astype(np.int32)
    out={}
    for name,s in score_list.items():
        out[name]=cluster(y,np.asarray(s,float),pid.astype(np.int32),weights)[0]
    return out

def boot_pooled(d, score_list, unit, tag='pooled'):
    y=d.label_full.to_numpy(float); tasks=d.benchmark.astype(str)+'::'+d.task_id.astype(str)
    _,pid=np.unique(tasks.to_numpy(),return_inverse=True); nt=int(pid.max()+1)
    rng=np.random.default_rng(sha_seed(unit,'POOLED',tag))
    weights=rng.multinomial(nt,np.full(nt,1/nt),size=DRAWS).astype(np.int32)
    return {name:cluster(y,np.asarray(s,float),pid.astype(np.int32),weights)[0] for name,s in score_list.items()}

def summarize_unit(d, scores, unit, contrasts=()):
    rows=[]; draw_rows=[]; benches=sorted(d.benchmark.unique()); all_draws={}
    for bench in benches:
        mask=d.benchmark.eq(bench).to_numpy(); q=d.loc[mask].reset_index(drop=True)
        for name,s in scores.items():
            ss=np.asarray(s,float)[mask] if len(s)==len(d) else np.asarray(s,float)
            v=metric_vec(q,ss)
            rows.append(dict(unit=unit,aggregation='benchmark',benchmark=bench,method=name,metric=METRICS[0],estimate=v[0],candidates=len(q),tasks=q.task_id.nunique(),mixed_label_tasks=int((q.groupby('task_id').label_full.nunique()>1).sum())))
            for j,m in enumerate(METRICS[1:],1): rows.append(dict(unit=unit,aggregation='benchmark',benchmark=bench,method=name,metric=m,estimate=v[j],candidates=len(q),tasks=q.task_id.nunique(),mixed_label_tasks=int((q.groupby('task_id').label_full.nunique()>1).sum())))
        all_draws[bench]=boot_bench(q,{name:np.asarray(s)[mask] for name,s in scores.items()},unit,bench)
    # Equal-benchmark macro, plus pooled AUROC and task-weighted pair/top1.
    bperf={}
    for bench in benches:
        mask=d.benchmark.eq(bench).to_numpy(); q=d.loc[mask].reset_index(drop=True)
        bperf[bench]={name:metric_vec(q,np.asarray(s)[mask]) for name,s in scores.items()}
    for name in scores:
        vals=np.stack([bperf[b][name] for b in benches])
        for j,m in enumerate(METRICS): rows.append(dict(unit=unit,aggregation='equal-benchmark macro',benchmark='MACRO',method=name,metric=m,estimate=float(np.nanmean(vals[:,j])),candidates=len(d),tasks=d.task_id.nunique(),mixed_label_tasks=int((d.groupby('task_id').label_full.nunique()>1).sum())))
    # pooled AUROC and task-weighted pair/top1 use the whole candidate population.
    for name,s in scores.items():
        v=metric_vec(d,s)
        for j,m in enumerate(METRICS): rows.append(dict(unit=unit,aggregation='pooled/task-weighted',benchmark='POOLED',method=name,metric=m,estimate=v[j],candidates=len(d),tasks=d.task_id.nunique(),mixed_label_tasks=int((d.groupby('task_id').label_full.nunique()>1).sum())))
    if contrasts:
        pooled_draws=boot_pooled(d,{m:np.asarray(scores[m],float) for pair in contrasts for m in pair if m in scores},unit,'|'.join(sorted(set(x for pair in contrasts for x in pair))))
        for base,method in contrasts:
            if base not in pooled_draws or method not in pooled_draws: continue
            delta=pooled_draws[method]-pooled_draws[base]
            point=metric_vec(d,scores[method])-metric_vec(d,scores[base])
            for j,metric in enumerate(METRICS):
                x=delta[:,j]; x=x[np.isfinite(x)]
                draw_rows.append(dict(unit=unit,aggregation='pooled/task-weighted',benchmark='POOLED',baseline=base,method=method,metric=metric,effect=point[j],lo=np.quantile(x,.025),hi=np.quantile(x,.975),p_boot=centered_boot_p(delta[:,j],point[j]),draws=len(x)))
    # Paired benchmark-stratified bootstrap; equal-benchmark aggregate contrasts.
    for base,method in contrasts:
        if base not in scores or method not in scores: continue
        per_b=[]
        for bench in benches:
            mask=d.benchmark.eq(bench).to_numpy(); q=d.loc[mask].reset_index(drop=True)
            z=all_draws[bench]
            diff=z[method]-z[base]; point=metric_vec(q,np.asarray(scores[method])[mask])-metric_vec(q,np.asarray(scores[base])[mask])
            per_b.append((point,diff))
            for j,m in enumerate(METRICS):
                draws=diff[:,j]; finite=draws[np.isfinite(draws)]
                draw_rows.append(dict(unit=unit,aggregation='benchmark',benchmark=bench,baseline=base,method=method,metric=m,effect=point[j],lo=np.quantile(finite,.025),hi=np.quantile(finite,.975),p_boot=centered_boot_p(draws,point[j]),draws=len(finite)))
        if per_b:
            mat=np.stack([x[1] for x in per_b]); pts=np.stack([x[0] for x in per_b]); dd=np.nanmean(mat,axis=0); pp=np.nanmean(pts,axis=0)
            for j,m in enumerate(METRICS):
                finite=dd[:,j][np.isfinite(dd[:,j])]
                draw_rows.append(dict(unit=unit,aggregation='equal-benchmark',benchmark='MACRO',baseline=base,method=method,metric=m,effect=pp[j],lo=np.quantile(finite,.025),hi=np.quantile(finite,.975),p_boot=centered_boot_p(dd[:,j],pp[j]),draws=len(finite)))
    return pd.DataFrame(rows),pd.DataFrame(draw_rows)

def score_methods(frame):
    deny=('prior_','crash','no_code','lr_','gate_','update_','stack_','M','ORACLE','coverage_','exposed_')
    result=[]
    for c in frame.columns:
        if c in KEY+['label_full','unit','split','outer','difficulty','coverage_r','exposed_pass_frac','crashed','no_code']: continue
        if c.startswith(deny) or c.startswith('cvmean_'): continue
        if pd.api.types.is_numeric_dtype(frame[c]) and frame[c].notna().any(): result.append(c)
    return result

def main():
    out=ROOT/HERE; out.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(ROOT/MAN)
    # Explicitly make crash-independent manifests; crashed is never selected as
    # a feature or filter in analyses 1 and 2. Labels and partition columns only.
    manifest=manifest[KEY+['label_full','split','outer','cv0','cv1','cv2','cv3','cv4']].copy()
    units={u:pd.read_csv(ROOT/RQ1/f'{u}_predictions.csv') for u in ['oof','fixed','external']}
    rq3={u:pd.read_csv(ROOT/RQ3/f'predictions_{u}.csv') for u in ['fixed','external']}
    allperf=[]; alleffects=[]; assignments=[]; checks=[]; unit_data={}; unit_scores={}
    for unit,pp in units.items():
        pop=manifest.loc[manifest.outer.ge(0)].copy() if unit=='oof' else (manifest.loc[manifest.split.eq('test')].copy() if unit=='fixed' else manifest.loc[manifest.benchmark.eq('LiveCodeBench')].copy())
        d=pop.merge(pp,on=KEY,validate='one_to_one',suffixes=('','_score'))
        assert len(d)==len(pop) and d.label_full.notna().all()
        methods=score_methods(d)
        # Refit priors only on the designated training partitions.
        prior=np.full(len(d),np.nan); m2=np.full(len(d),np.nan); m3=np.full(len(d),np.nan)
        parts=sorted(d.outer.unique()) if unit=='oof' else [unit]
        for part in parts:
            teix=(d.outer.eq(part).to_numpy() if unit=='oof' else np.ones(len(d),bool))
            te=d.loc[teix].copy()
            if unit=='oof': tr=manifest.loc[manifest[f'cv{int(part)}'].eq('train')].copy()
            elif unit=='fixed': tr=manifest.loc[manifest.split.eq('train')].copy()
            else: tr=manifest.loc[manifest.benchmark.ne('LiveCodeBench') & manifest.split.eq('train')].copy()
            assert set(tr.task_id).isdisjoint(te.task_id), (unit,part,'task overlap')
            pr=tr.groupby('model').label_full.mean()
            prior[teix]=te.model.map(pr).to_numpy(float)
            m2[teix]=enc_fit(tr,te)
            # M3 uses recorded status but appears only as an explicit comparator,
            # never in the crash-independent arm.
            full=pd.read_csv(ROOT/MAN).loc[:,KEY+['label_full','crashed','split','outer','cv0','cv1','cv2','cv3','cv4']]
            # align training rows from the same original manifest partition
            if unit=='oof': tr3=full.loc[full[f'cv{int(part)}'].eq('train')]
            elif unit=='fixed': tr3=full.loc[full.split.eq('train')]
            else: tr3=full.loc[full.benchmark.ne('LiveCodeBench')&full.split.eq('train')]
            te3=full.set_index(KEY).loc[pd.MultiIndex.from_frame(te[KEY])].reset_index()
            m3[teix]=enc_fit(tr3,te3,status=True)
            assignments.append(dict(unit=unit,partition=part,training_candidates=len(tr),training_tasks=tr.task_id.nunique(),evaluation_candidates=len(te),evaluation_tasks=te.task_id.nunique(),task_disjoint=True,features_M2='model,benchmark',features_M3='model,benchmark,crashed'))
        d['_generator_prior']=prior; d['_M2']=m2; d['_M3']=m3
        # Verify frozen benchmark-level outputs where present.
        check_prior='prior_model' in d and np.allclose(d._generator_prior,d.prior_model,rtol=0,atol=1e-10,equal_nan=True)
        check_m2='lr_identity' in d and np.allclose(d._M2,d.lr_identity,rtol=0,atol=1e-8,equal_nan=True)
        checks.append(dict(unit=unit,check='recomputed generator prior equals frozen prior_model',passed=bool(check_prior),detail='training labels only'))
        checks.append(dict(unit=unit,check='recomputed M2 equals frozen lr_identity',passed=bool(check_m2),detail='training labels only; model+benchmark categories'))
        checks.append(dict(unit=unit,check='crash-independent RQ1 population unfiltered by crash',passed=bool(len(d)==len(pop)),detail=f'{len(d)} rows; no crash column in predictor design'))
        scoremap={'Generator prior':prior,'M2':m2,'M3':m3}
        cover=[]
        for meth in methods:
            arr=pd.to_numeric(d[meth],errors='coerce').to_numpy(float)
            nvalid=np.isfinite(arr)
            cover.append(dict(unit=unit,method=meth,candidates=len(d),scored=int(nvalid.sum()),missing=int((~nvalid).sum()),coverage=float(nvalid.mean())))
            if nvalid.all(): scoremap[meth]=arr
        pair=[(b,m) for b in ['Generator prior','M2'] for m in methods if m in scoremap]
        perf,eff=summarize_unit(d,scoremap,unit,pair)
        allperf.append(perf); alleffects.append(eff); unit_data[unit]=d; unit_scores[unit]=scoremap
        pd.DataFrame(cover).to_csv(out/f'{unit}_score_coverage.csv',index=False)
    pd.concat(allperf).to_csv(out/'rq1_performance.csv',index=False)
    effects=pd.concat(alleffects,ignore_index=True); effects['p_bh_exploratory']=np.nan
    for keys,g in effects.groupby(['unit','aggregation','benchmark','baseline','metric']): effects.loc[g.index,'p_bh_exploratory']=fdr_bh(g.p_boot)
    effects.to_csv(out/'rq1_paired_effects.csv',index=False)
    pd.DataFrame(assignments).to_csv(out/'fit_partitions.csv',index=False)

    # RQ3 M2+score fixed/external; training uses the exact historical validation
    # scores (fixed) or pooled in-distribution OOF scores (external), never eval labels.
    # Reuse score extraction from the verified RQ3 script; its crash field is not
    # passed to this fit and is not used in filtering.
    val_all=pd.read_csv(ROOT/'data/partitions/validation_scores.csv')
    meta=set(KEY+['label_full','crashed','no_code','exposed_pass_frac','split','outer','cv0','cv1','cv2','cv3','cv4'])
    val_scores={c:pd.to_numeric(val_all[c],errors='coerce').fillna(.5).to_numpy(float) for c in val_all.columns if c not in meta}
    valcov=pd.read_csv(ROOT/'data/partitions/validation_score_coverage.csv')
    val=val_all[KEY+['label_full']].copy()
    aug_perf=[]; aug_eff=[]; diff_effect=[]; taskdec=[]; headroom=[]; rowpred=[]; lineage=[]
    for unit in ['fixed','external']:
        evald=rq3[unit].copy()
        # Raw eval scores are saved as base_* columns; these key joins are exact.
        if unit=='fixed':
            tr=val.copy(); raw_train=val_scores
            source='saved validation predictions'
        else:
            # Use OOF source predictions only for fitting external augmentation.
            oofall=pd.read_csv(ROOT/RQ3/'predictions_oof_all.csv')
            tr=oofall[KEY+['label_full']].copy()
            # Match score source names from external base score columns; RQ3's
            # score lineage is recorded separately and may use cvmean fields.
            raw_train={}
            for c in evald.columns:
                if c.startswith('base_'):
                    nm=c[5:]
                    if nm in oofall: raw_train[nm]=pd.to_numeric(oofall[nm],errors='coerce').fillna(.5).to_numpy(float)
            source='saved in-distribution OOF predictions'
        # Match evaluation raw score names and fitted M3 augmentation outputs.
        eval_scores={}
        for c in evald.columns:
            if c.startswith('base_'):
                nm=c[5:]; arr=pd.to_numeric(evald[c],errors='coerce').fillna(.5).to_numpy(float)
                eval_scores[nm]=arr
        augmented={}; base_m2=np.asarray(evald.M2,float); base_m3=np.asarray(evald.M3,float)
        assert set(tr.task_id.astype(str)).isdisjoint(evald.task_id.astype(str)), (unit,'augmentation tasks overlap')
        def digest_ids(df):
            payload='\n'.join('|'.join(map(str,r)) for r in sorted(map(tuple,df[KEY].to_numpy()))).encode()
            return hashlib.sha256(payload).hexdigest()
        lineage.append(dict(unit=unit,fit_source=source,fit_candidates=len(tr),fit_tasks=tr.task_id.nunique(),evaluation_candidates=len(evald),evaluation_tasks=evald.task_id.nunique(),task_disjoint=True,fit_candidate_id_sha256=digest_ids(tr),evaluation_candidate_id_sha256=digest_ids(evald),fit_features='model,benchmark,logit(clipped score)',feature_transform=f'logit(clip(x,{EPS},{1-EPS}))',crash_used_as_feature=False))
        for nm,st in raw_train.items():
            if nm not in eval_scores: continue
            if len(st)!=len(tr): continue
            if len(evald) != len(unit_data[unit]):
                # Reorder source RQ1 population to the RQ3 key order.
                pass
            # The OOF source file is in the canonical candidate order and labels;
            # validation score arrays are in manifest validation order.
            if unit=='external':
                tr_score=pd.to_numeric(oofall[nm],errors='coerce').fillna(.5).to_numpy(float)
                trfit=tr.copy()
            else: tr_score=np.asarray(st,float); trfit=tr
            pred=enc_fit(trfit,evald.rename(columns={'crashed':'crashed'}),tr_score,eval_scores[nm],status=False)
            augmented[nm]=pred
            # For ICT seed ensemble, average score configurations at the score
            # level before fitting, matching the RQ3 ensemble convention.
        for prefix in ['orig','notrace']:
            seednames=[f'{prefix}_s{s}' for s in (42,43,44)]
            ok=[n for n in seednames if n in raw_train and n in eval_scores]
            if len(ok)==3:
                if unit=='fixed': st=np.mean(np.column_stack([raw_train[n] for n in ok]),axis=1)
                else: st=np.mean(np.column_stack([pd.to_numeric(oofall[n],errors='coerce').fillna(.5).to_numpy(float) for n in ok]),axis=1)
                se=np.mean(np.column_stack([eval_scores[n] for n in ok]),axis=1)
                augmented[f'{prefix}_seed_average']=enc_fit(trfit,evald,st,se,status=False)
            # Like the historical RQ3 M4/M5 descriptive ensembles, average
            # the three independently fitted held-out probabilities.
            fitted=[augmented[n] for n in seednames if n in augmented]
            if len(fitted)==3:
                augmented[f'{prefix}_seed_probability_average']=np.mean(np.column_stack(fitted),axis=1)
        # M2 and M3 baseline comparisons and full metrics.
        for method,pred in augmented.items():
            m3col=('M3+'+method) if ('M3+'+method) in evald.columns else ('M5_seed_average' if method in ('orig_seed_average','orig_seed_probability_average') else ('M4_seed_average' if method in ('notrace_seed_average','notrace_seed_probability_average') else None))
            if m3col is None or m3col not in evald.columns:
                checks.append(dict(unit=unit,check=f'M3 augmentation available for {method}',passed=False,detail='No matching saved M3 augmentation score'))
                continue
            m3aug=evald[m3col].to_numpy(float)
            checks.append(dict(unit=unit,check=f'M3 augmentation available for {method}',passed=True,detail=m3col))
            rowpred.append(evald[KEY+['label_full']].assign(unit=unit,method=method,M2=base_m2,M3=base_m3,M2_plus_score=pred,M3_plus_score=m3aug,base_score_column='base_'+method,m3_augmentation_column=m3col))
            for base_name,bpred in [('M2',base_m2),('M3',base_m3)]:
                augmented_pred=pred if base_name=='M2' else m3aug
                scorelist={base_name:bpred,'augmented':augmented_pred}
                perf,eff=summarize_unit(evald,scorelist,unit,[(base_name,'augmented')])
                # Score label and fitting source in every result row.
                perf['score']=method; perf['fit_source']=source; aug_perf.append(perf)
                eff['score']=method; eff['fit_source']=source; eff['baseline']=base_name; aug_eff.append(eff)
            # Difference between incremental effects, using identical task draws.
            ddrows=[]; dbdraws=[]
            bnames=sorted(evald.benchmark.unique())
            for bench in bnames:
                mask=evald.benchmark.eq(bench).to_numpy(); q=evald.loc[mask].reset_index(drop=True)
                ss={'M2':base_m2[mask],'M2+score':pred[mask],'M3':base_m3[mask],'M3+score':m3aug[mask]}
                bd=boot_bench(q,ss,unit,bench,'M2-v-M3|'+method)
                point=(metric_vec(q,ss['M2+score'])-metric_vec(q,ss['M2']))-(metric_vec(q,ss['M3+score'])-metric_vec(q,ss['M3']))
                draws=(bd['M2+score']-bd['M2'])-(bd['M3+score']-bd['M3'])
                dbdraws.append(draws)
                for j,metric in enumerate(METRICS):
                    x=draws[:,j]; x=x[np.isfinite(x)]
                    ddrows.append(dict(unit=unit,aggregation='benchmark',benchmark=bench,score=method,metric=metric,effect=point[j],lo=np.quantile(x,.025),hi=np.quantile(x,.975),p_boot=centered_boot_p(draws[:,j],point[j]),draws=len(x),M2_increment='M2+score - M2',M3_increment='M3+score - M3'))
            if dbdraws:
                dr=np.nanmean(np.stack(dbdraws),axis=0); pvals=[]
                for j,metric in enumerate(METRICS):
                    point=float(np.mean([r['effect'] for r in ddrows if r['aggregation']=='benchmark' and r['metric']==metric]))
                    x=dr[:,j]; x=x[np.isfinite(x)]
                    ddrows.append(dict(unit=unit,aggregation='equal-benchmark',benchmark='MACRO',score=method,metric=metric,effect=point,lo=np.quantile(x,.025),hi=np.quantile(x,.975),p_boot=centered_boot_p(dr[:,j],point),draws=len(x),M2_increment='M2+score - M2',M3_increment='M3+score - M3'))
            diff_effect.extend(ddrows)
            # Task selection changes using expected correctness contribution and
            # candidate set of maximum-score ties. Align by candidate key.
            for base_name,bpred in [('M2',base_m2),('M3',base_m3)]:
                augmented_pred=pred if base_name=='M2' else m3aug
                tmp=evald.copy(); tmp['_base']=bpred; tmp['_aug']=augmented_pred
                for tid,g in tmp.groupby('task_id',sort=False):
                    def top(g,col):
                        mx=g[col].max(); return set(map(tuple,g.loc[g[col].eq(mx),KEY].to_numpy())),float(g.loc[g[col].eq(mx),'label_full'].mean())
                    sb,cb=top(g,'_base'); sa,ca=top(g,'_aug')
                    taskdec.append(dict(unit=unit,benchmark=g.benchmark.iloc[0],task_id=tid,score=method,baseline=base_name,base_expected=cb,aug_expected=ca,change=ca-cb,category='improved' if ca>cb+1e-12 else ('worsened' if ca<cb-1e-12 else 'unchanged'),top_set_changed=sb!=sa,base_top_ids=';'.join(str(x[-1]) for x in sorted(sb)),aug_top_ids=';'.join(str(x[-1]) for x in sorted(sa))))
        # Headroom, once per evaluation population.
        for name,p in [('M2',base_m2),('M3',base_m3)]:
            tmp=evald.assign(_s=p)
            contributions=tmp.groupby('task_id',sort=False).apply(lambda g: float(g.loc[g._s.eq(g._s.max()),'label_full'].mean()),include_groups=False)
            oracle=tmp.groupby('task_id').label_full.max().mean()
            headroom.append(dict(unit=unit,baseline=name,top1=float(contributions.mean()),oracle_top1=float(oracle),remaining_headroom=float(oracle-contributions.mean()),candidates=len(tmp),tasks=tmp.task_id.nunique(),mixed_label_tasks=int((tmp.groupby('task_id').label_full.nunique()>1).sum())))
    # OOF has no fitted score augmentation by design, but headroom for the
    # fold-local metadata-only M2 and status-aware M3 is estimable from its
    # saved, task-disjoint outer-fold probabilities.
    oof_head=pd.read_csv(ROOT/RQ3/'predictions_oof_all.csv')
    for name in ['M2','M3']:
        tops=[]
        for _,g in oof_head.groupby('task_id',sort=False):
            s=pd.to_numeric(g[name],errors='coerce').to_numpy(float)
            tops.append(float(g.loc[s==s.max(),'label_full'].mean()))
        oracle=float(oof_head.groupby('task_id').label_full.max().mean())
        headroom.append(dict(unit='oof',baseline=name,top1=float(np.mean(tops)),oracle_top1=oracle,remaining_headroom=float(oracle-np.mean(tops)),candidates=len(oof_head),tasks=oof_head.task_id.nunique(),mixed_label_tasks=int((oof_head.groupby('task_id').label_full.nunique()>1).sum())))
    if aug_perf: pd.concat(aug_perf,ignore_index=True).to_csv(out/'m2_augmentation_performance.csv',index=False)
    if aug_eff:
        ae=pd.concat(aug_eff,ignore_index=True)
        # Preserve the archived centered-bootstrap BH family for the M2 ensemble.
        for _,g in ae.groupby(['unit','aggregation','benchmark','baseline','metric']):
            ae.loc[g.index,'p_bh_exploratory']=fdr_bh(g.p_boot)
        ae.to_csv(out/'m2_augmentation_effects.csv',index=False)
    pd.DataFrame(taskdec).to_csv(out/'task_selection_changes.csv',index=False)
    if rowpred: pd.concat(rowpred,ignore_index=True).to_csv(out/'candidate_level_augmentation_predictions.csv',index=False)
    if diff_effect:
        dif=pd.DataFrame(diff_effect); dif['p_bh_exploratory']=np.nan
        for _,g in dif.groupby(['unit','aggregation','benchmark','metric']): dif.loc[g.index,'p_bh_exploratory']=fdr_bh(g.p_boot)
        dif.to_csv(out/'m2_m3_increment_difference.csv',index=False)
    if taskdec:
        td=pd.DataFrame(taskdec).groupby(['unit','benchmark','score','baseline','category','top_set_changed'],dropna=False).size().rename('tasks').reset_index(); td.to_csv(out/'task_selection_summary.csv',index=False)
    pd.DataFrame(headroom).to_csv(out/'selection_headroom.csv',index=False)
    pd.DataFrame(lineage).to_csv(out/'augmentation_fit_lineage.csv',index=False)
    (out/'validation_checks.json').write_text(json.dumps(checks,indent=2))

    metadata={'scope':'released frozen predictions only','crash_independent_analyses':['RQ1 full population; no crash feature or crash-defined filtering','M2 score augmentation; no crash feature or crash-defined filtering'],'status_comparator':'M3 included only in explicitly paired status comparison / headroom','bootstrap_replicates':DRAWS,'bootstrap_seed_rule':SEED_RULE,'score_transform':f'logit(clip(score,{EPS},{1-EPS}))','logistic':'L2 C=1, intercept, one-hot model+benchmark, max_iter=1000, tol=1e-9','OOF_augmented_stacking':'not performed; no valid nested score lineage','checks':checks}
    (out/'analysis_metadata.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps({'units':{u:{'n':len(x),'tasks':x.task_id.nunique()} for u,x in unit_data.items()},'checks':checks,'methods':{u:len(s) for u,s in unit_scores.items()},'augmented':{u:len([c for c in rq3[u].columns if c.startswith('base_')]) for u in rq3}},indent=2))

if __name__=='__main__': main()
