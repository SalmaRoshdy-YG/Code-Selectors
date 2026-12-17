"""RQ3 analysis. Run from the standalone replication package environment.

This script reads the released frozen artifacts, fits only small CPU logistic
meta-models, and writes exclusively beneath results/generated/rq3/.
It does not train or alter a neural evaluator.
"""
from __future__ import annotations
import hashlib, json, os, re, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

_PACKAGE_ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(_PACKAGE_ROOT))
from src.frozen import manifest, K
from src.metrics import cluster

ROOT=_PACKAGE_ROOT
OUT=Path(os.environ.get('RQ3_OUTPUT_DIR', str(ROOT/'results/generated/rq3')))
DATA=ROOT/'data/augmentation'
SCORES=ROOT/'data/partitions'
DRAWS=10_000
BOOT_SEED=20261212
EPS=1e-6
C=1.0

def stable_seed(*parts):
    h=hashlib.sha256(('rq3-v1|'+'|'.join(map(str,parts))).encode()).digest()
    return int.from_bytes(h[:8],'little')

def raw_method(name):
    non_scores=set(K)|{'label_full','crashed','crash','no_code','ORACLE_pass','ORACLE','split','outer','cv0','cv1','cv2','cv3','cv4','difficulty','coverage_r','exposed_pass_frac','off','lab','cause','unit'}
    return name not in non_scores and not name.startswith(('prior_','gate_','lr_','stack_','update_','cvmean_'))

def read_predictions(unit):
    if unit=='oof':
        meta=manifest();meta=meta[meta.outer.ge(0)].copy()
        raw=pd.read_csv(ROOT/'data/predictions/oof_predictions.csv')
        d=meta.merge(raw,on=K,validate='one_to_one',suffixes=('','_score'))
        for c in raw.columns:
            if c not in K:d[c]=raw[c].to_numpy()
    else:
        source=pd.read_csv(DATA/f'predictions_{unit}.csv')
        fields=K+['label_full','crashed','no_code','exposed_pass_frac']
        if 'outer' in source:fields.append('outer')
        d=source[fields].copy()
        for c in source.columns:
            if c.startswith('base_'):d[c[5:]]=pd.to_numeric(source[c],errors='coerce')
    assert not d.duplicated(K).any()
    return d

def source_validation_scores():
    d=pd.read_csv(SCORES/'validation_scores.csv')
    keycols=set(K+['label_full','crashed','no_code','exposed_pass_frac','split','outer','cv0','cv1','cv2','cv3','cv4'])
    scores={};cov=[];sources={}
    for c in d.columns:
        if c in keycols: continue
        a=pd.to_numeric(d[c],errors='coerce').to_numpy(float)
        bad=~np.isfinite(a)|(a<0);a[bad]=.5
        scores[c]=a
        cov.append(dict(method=c,dev_rows=len(d),score_rows=int((~bad).sum()),neutral_or_missing=int(bad.sum()),key_missing=0))
        sources[c]='data/partitions/validation_scores.csv'
    assert len(d)==498 and d.task_id.nunique()==166
    return d,scores,pd.DataFrame(cov),sources

def design_fit(train, test, features, extra_train=None, extra_test=None):
    cats=features
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    a=enc.fit_transform(train[cats]); b=enc.transform(test[cats])
    if 'crashed' in features:
        # categorical list deliberately only contains columns; append binary status.
        pass
    if extra_train is not None:
        a=np.c_[a,np.asarray(extra_train,float)]
        b=np.c_[b,np.asarray(extra_test,float)]
    m=LogisticRegression(C=C,max_iter=1000,tol=1e-9)
    m.fit(a,train.label_full.astype(int))
    assert max(m.n_iter_)<1000
    return m, expit(m.decision_function(b)), enc

def fit_configuration(train,test,mode,score_train=None,score_test=None):
    """M1-M3 and augmented variants with common one-hot/L2 logistic policy."""
    cols=['model']
    if mode in ('M2','M3') or mode.startswith(('M3+','M6+')): cols=['model','benchmark']
    extra=None
    if mode=='M3' or mode.startswith(('M3+','M6+')):
        # Make recorded status a binary numeric feature in all M3+ models.
        cols=cols+['crashed']
    if score_train is not None:
        st=np.clip(np.asarray(score_train,float),EPS,1-EPS)
        se=np.clip(np.asarray(score_test,float),EPS,1-EPS)
        extra=(logit(st),) if np.ndim(st)==1 else tuple(logit(st[:,j]) for j in range(st.shape[1]))
        extra_test=(logit(se),) if np.ndim(se)==1 else tuple(logit(se[:,j]) for j in range(se.shape[1]))
        extra=np.column_stack(extra); extra_test=np.column_stack(extra_test)
    else: extra_test=None
    # OneHotEncoder can encode the binary crash field too; this is a categorical
    # encoding mismatch with the historical status logit. Instead, separate it.
    if 'crashed' in cols:
        cat=[c for c in cols if c!='crashed']
        enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
        a=enc.fit_transform(train[cat]); b=enc.transform(test[cat])
        a=np.c_[a,train.crashed.to_numpy(float)]; b=np.c_[b,test.crashed.to_numpy(float)]
        if score_train is not None:
            a=np.c_[a,extra]; b=np.c_[b,extra_test]
        model=LogisticRegression(C=C,max_iter=1000,tol=1e-9).fit(a,train.label_full.astype(int))
        assert max(model.n_iter_)<1000
        return expit(model.decision_function(b)), model
    if mode=='M0':
        p=float(train.label_full.mean())
        return np.full(len(test),p), {'prevalence':p}
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    a=enc.fit_transform(train[cols]); b=enc.transform(test[cols])
    model=LogisticRegression(C=C,max_iter=1000,tol=1e-9).fit(a,train.label_full.astype(int))
    assert max(model.n_iter_)<1000
    return expit(model.decision_function(b)),model

def fit_augmented(train,test,score_train,score_test):
    return fit_configuration(train,test,'M3+score',score_train,score_test)

def cohort_masks(d):
    return {'full':np.ones(len(d),bool),
            'recorded_nc':d.crashed.eq(0).to_numpy(),
            'recorded_nc_exposed_pass':(d.crashed.eq(0)&d.exposed_pass_frac.eq(1)).to_numpy()}

def point_metrics(d,s):
    y=d.label_full.to_numpy(int); task=d.task_id.astype(str).to_numpy(); s=np.asarray(s,float)
    if not (np.isfinite(s).all() and len(s)==len(y)): raise ValueError('nonfinite/misaligned predictions')
    auc=roc_auc_score(y,s) if np.unique(y).size==2 else np.nan
    ap=average_precision_score(1-y,1-s) if np.unique(y).size==2 else np.nan
    pair=[]; top=[]
    for _,g in pd.DataFrame({'task':task,'y':y,'s':s}).groupby('task',sort=False):
        yy=g.y.to_numpy(); ss=g.s.to_numpy(); topv=ss.max(); top.append(float(yy[ss==topv].mean()))
        wins=[]
        for i in range(len(yy)):
            for j in range(i+1,len(yy)):
                if yy[i]==yy[j]: continue
                wins.append(.5 if ss[i]==ss[j] else float((ss[i]>ss[j])==(yy[i]>yy[j])))
        if wins: pair.append(float(np.mean(wins)))
    # Problem-level Somers' D: rank task mean score against task correctness
    # rate, applying the same tau-b to Somers-D correction as frozen metrics.py.
    from scipy.stats import kendalltau
    taskdf=pd.DataFrame({'task':task,'y':y,'s':s}).groupby('task',sort=False).agg(y=('y','mean'),s=('s','mean'))
    tau=kendalltau(taskdf.s,taskdf.y).statistic if len(taskdf)>1 else np.nan
    ux=len(taskdf)**2-int(taskdf.s.value_counts().to_numpy()@taskdf.s.value_counts().to_numpy())
    uy=len(taskdf)**2-int(taskdf.y.value_counts().to_numpy()@taskdf.y.value_counts().to_numpy())
    somers=float(tau*np.sqrt(ux/uy)) if uy and np.isfinite(tau) else np.nan
    out={'auc':float(auc),'auprc_incorrect':float(ap),'macro_pair':float(np.mean(pair)) if pair else np.nan,
         'top1':float(np.mean(top)) if top else np.nan,'somers_d':somers,
         'brier':float(brier_score_loss(y,s)) if np.all((s>=0)&(s<=1)) else np.nan,
         'log_loss':float(log_loss(y,np.clip(s,EPS,1-EPS),labels=[0,1])) if np.all((s>=0)&(s<=1)) else np.nan,
         'n':len(d),'tasks':d.task_id.nunique(),'mixed_tasks':int(pd.DataFrame({'t':task,'y':y}).groupby('t').y.nunique().eq(2).sum()),
         'prevalence':float(y.mean())}
    # Fit calibration regressions once per reported held-out cohort below;
    # this function is also used for every benchmark/method point estimate.
    out['calibration_intercept']=np.nan;out['calibration_slope']=np.nan
    return out

def independent_task_metrics(d,s):
    """Separate slow reference used for point-estimate verification."""
    vals=point_metrics(d,s)
    y=d.label_full.to_numpy(int); ss=np.asarray(s,float); tasks=d.task_id.astype(str).to_numpy()
    groups=[]
    for t in pd.unique(tasks): groups.append(np.flatnonzero(tasks==t))
    pair=[];top=[]
    for ids in groups:
        yy=y[ids]; zz=ss[ids]
        top.append(np.mean(yy[zz==np.max(zz)]))
        wins=[]
        for i in range(len(ids)):
            for j in range(len(ids)):
                if yy[i]!=1 or yy[j]!=0: continue
                wins.append(1. if zz[i]>zz[j] else .5 if zz[i]==zz[j] else 0.)
        if wins: pair.append(np.mean(wins))
    return {'auc':vals['auc'],'macro_pair':float(np.mean(pair)) if pair else np.nan,'top1':float(np.mean(top)) if top else np.nan}

def bootstrap_draws(d,score_dict,base_name,method_names,unit,cohort,bench):
    """Task-clustered paired draws for AUC, macro pair and expected top1."""
    part=d.copy().reset_index(drop=True)
    part=part[part.benchmark.eq(bench)].reset_index(drop=True)
    y=part.label_full.to_numpy(float)
    tid=part.task_id.astype(str).to_numpy()
    # Candidate task IDs are unique within a benchmark and all candidates/tasks
    # receive the same multinomial multiplicities for each paired comparison.
    uniq, pid=np.unique(tid,return_inverse=True); n=len(uniq)
    rng=np.random.default_rng(stable_seed(unit,cohort,bench))
    weights=rng.multinomial(n,np.full(n,1/n),size=DRAWS).astype(np.int32)
    scores={}
    for m in [base_name]+method_names:
        if m not in score_dict: continue
        s=np.asarray(score_dict[m],float)
        if len(s)!=len(d): raise ValueError((m,len(s),len(d)))
        # Apply exactly the same row/benchmark mask as candidates.
        s=s[d.benchmark.eq(bench).to_numpy()]
        if len(s)!=len(part): raise ValueError(('score cohort alignment',m,len(s),len(part)))
        arr,_,_,_=cluster(y,s,pid,weights)
        scores[m]=arr
    return scores

def adjust_pvalues(values,method):
    """Small dependency-free Holm/BH adjustment; preserves NaN positions."""
    p=np.asarray(values,float); out=np.full(len(p),np.nan); ok=np.flatnonzero(np.isfinite(p))
    if not len(ok): return out
    order=ok[np.argsort(p[ok])]; m=len(order)
    if method=='holm':
        adj=np.maximum.accumulate(np.array([(m-i)*p[idx] for i,idx in enumerate(order)]))
    else:
        raw=np.array([m*p[idx]/(i+1) for i,idx in enumerate(order)])
        adj=np.minimum.accumulate(raw[::-1])[::-1]
    out[order]=np.minimum(1,np.asarray(adj,float)); return out

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def calibrations(d, scores, unit, cohort):
    rows=[]
    for name,s in scores.items():
        z=d.copy(); z['score']=np.asarray(s,float)
        y=z.label_full.to_numpy(int); p=z.score.to_numpy(float)
        for k in range(10):
            lo=k/10; hi=(k+1)/10
            mask=(p>=lo)&((p<hi) if k<9 else (p<=hi))
            if mask.any(): rows.append(dict(unit=unit,cohort=cohort,method=name,bin=k,lower=lo,upper=hi,n=int(mask.sum()),mean_pred=float(p[mask].mean()),observed=float(y[mask].mean())))
    return rows

def calibration_statistics(d,s):
    y=d.label_full.to_numpy(int); p=np.asarray(s,float)
    if len(np.unique(y))<2 or not np.isfinite(p).all() or np.unique(p).size<2:
        return {'calibration_intercept':np.nan,'calibration_slope':np.nan}
    x=logit(np.clip(p,EPS,1-EPS)).reshape(-1,1)
    model=LogisticRegression(C=1e8,max_iter=1000,tol=1e-10).fit(x,y)
    return {'calibration_intercept':float(model.intercept_[0]),'calibration_slope':float(model.coef_[0,0])}

def selection_rows(d,scores,unit,cohort):
    rows=[]
    for method,s in scores.items():
        base_name='M3'
        if base_name not in scores or method==base_name:continue
        sb=[];sa=[];dis=[];rescue=[];regress=[];oracle=[];random=[]
        fixed={g:[] for g in sorted(d.model.unique())}; fixed_eligible={g:0 for g in fixed}
        for _,g in d.assign(_rq3_s=np.asarray(s,float),_rq3_b=np.asarray(scores[base_name],float)).groupby('task_id',sort=False):
            y=g.label_full.to_numpy(float); b=g['_rq3_b'].to_numpy(); a=g['_rq3_s'].to_numpy()
            bi=np.flatnonzero(b==b.max()); ai=np.flatnonzero(a==a.max())
            pb=float(y[bi].mean()); pa=float(y[ai].mean())
            sb.append(pb);sa.append(pa)
            # Independent uniform tie breaking: P(selected candidates differ).
            dis.append(1-len(set(bi)&set(ai))/(len(bi)*len(ai)))
            rescue.append((1-pb)*pa);regress.append(pb*(1-pa))
            oracle.append(float(y.max()));random.append(float(y.mean()))
            for gen in fixed:
                candidates=y[g.model.to_numpy()==gen]
                if len(candidates):
                    fixed[gen].append(float(candidates.mean())); fixed_eligible[gen]+=1
        rows.append(dict(unit=unit,cohort=cohort,method=method,tasks=d.task_id.nunique(),
                         selection_disagreement=float(np.mean(dis)),baseline_success=float(np.mean(sb)),augmented_success=float(np.mean(sa)),
                         expected_rescue=float(np.mean(rescue)),expected_regression=float(np.mean(regress)),net_top1=float(np.mean(sa)-np.mean(sb)),
                         random_selection=float(np.mean(random)),oracle_success=float(np.mean(oracle)),oracle_gap=float(np.mean(oracle)-np.mean(sa))))
        for gen,v in fixed.items():
            if not v: continue
            rows.append(dict(unit=unit,cohort=cohort,method=method+'_vs_fixed_generator_'+gen,tasks=fixed_eligible[gen],
            selection_disagreement=np.nan,baseline_success=float(np.mean(v)),augmented_success=float(np.mean(sa)),expected_rescue=np.nan,expected_regression=np.nan,
            net_top1=float(np.mean(sa)-np.mean(v)),random_selection=float(np.mean(random)),oracle_success=float(np.mean(oracle)),oracle_gap=float(np.mean(oracle)-np.mean(sa))))
    return rows

def within_generator_auc(d,scores,unit,cohort):
    strata=['benchmark','model']+(['outer'] if unit=='oof' else [])
    rows=[]
    for keys,g in d.groupby(strata,sort=True):
        if not isinstance(keys,tuple): keys=(keys,)
        rec=dict(unit=unit,cohort=cohort,benchmark=keys[0],generator=keys[1],fold=keys[2] if unit=='oof' else 'all',n=len(g),correct=int(g.label_full.sum()))
        y=g.label_full.to_numpy(int); idx=g.index.to_numpy()
        for method,s in scores.items():
            z=np.asarray(s,float)[idx]
            rec[method]=float(roc_auc_score(y,z)) if np.unique(y).size==2 else np.nan
            if np.unique(y).size==2 and np.ptp(z)==0: assert rec[method]==.5
        rows.append(rec)
    cells=pd.DataFrame(rows)
    aggs=[]
    meth=list(scores)
    for (b,c),g in cells.groupby(['benchmark','cohort'],dropna=False):
        for method in meth:
            v=g[method].dropna(); valid=cells.loc[v.index,'n']
            aggs.append(dict(unit=unit,cohort=cohort,benchmark=b,generator='EQUAL_CELL',fold='all',method=method,
                             aggregation='equal-cell',within_generator_auc=float(v.mean()) if len(v) else np.nan,
                             defined_cells=len(v),candidate_weighted_auc=float(np.average(v,weights=valid)) if len(v) else np.nan))
    return rows,aggs

def save_csv(rows,path):
    pd.DataFrame(rows).to_csv(path,index=False)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    start=time.time(); full=manifest().reset_index(drop=True)
    oof=read_predictions('oof'); fixed=read_predictions('fixed'); external=read_predictions('external')
    val,val_scores,val_cov,dev_source_paths=source_validation_scores()
    val_cov.to_csv(OUT/'validation_score_coverage.csv',index=False)
    # Parsing/abstention coverage is supplied as archived summary metadata; raw judge responses are not part of this statistical package.
    pd.read_csv(DATA/'evaluation_score_coverage.csv').to_csv(OUT/'evaluation_score_coverage.csv',index=False)
    # Exact source partitions and key-level disjointness.
    assert set(val.task_id).isdisjoint(fixed.task_id) and set(val.task_id).isdisjoint(external.task_id)
    assert set(oof.task_id).isdisjoint(external.task_id)
    assert len(oof)==5010 and len(fixed)==507 and len(external)==1833

    # OOF outer predictions: only metadata/status configurations. Score stacking
    # is intentionally withheld because OOF score lineage is not nested with
    # respect to each outer fold's training labels.
    oof_models={m:np.full(len(oof),np.nan) for m in ['M0','M1','M2','M3']}
    oof_logs=[]
    for k,g in oof.groupby('outer',sort=True):
        tr=full[full[f'cv{int(k)}'].eq('train')].copy()
        te=g.copy(); assert set(tr.task_id).isdisjoint(te.task_id)
        for mode in ['M0','M1','M2','M3']:
            pred,_=fit_configuration(tr,te,mode)
            oof_models[mode][g.index]=pred
            oof_logs.append(dict(unit='oof',partition=f'cv{k}',model=mode,train_rows=len(tr),train_tasks=tr.task_id.nunique(),eval_rows=len(te),eval_tasks=te.task_id.nunique(),task_disjoint=True))

    # Fixed test: validation-prediction fitting population (498 rows, 166 tasks).
    # The base checkpoint was selected using this validation set; outer test is
    # disjoint and remains untouched. This is explicitly exploratory.
    fit_sets={
      'fixed':(val,fixed),
      # External stacks use the complete cross-fitted in-distribution OOF source;
      # no LCB labels or task IDs enter fitting. OOF scores are honest for their
      # own source rows; external full/cvmean scores have a documented model-count shift.
      'external':(oof,external)
    }
    fit_scores={}; pred_rows=[]; fit_log=[]; validation_feature_by_unit={}
    for unit,(train,test0) in fit_sets.items():
        test=test0.copy().reset_index(drop=True); train=train.copy().reset_index(drop=True)
        assert set(train.task_id).isdisjoint(test.task_id)
        base_scores={}
        if unit=='fixed':
            base_scores=val_scores
            test_pred=read_predictions('fixed').reset_index(drop=True)
        else:
            source_pred=read_predictions('oof')
            source_pred=source_pred.reset_index(drop=True)
            assert source_pred[K].reset_index(drop=True).equals(train[K].reset_index(drop=True)),'OOF development scores are not in candidate-key order'
            base_scores={c:source_pred[c].to_numpy(float) for c in source_pred if raw_method(c)}
            test_pred=read_predictions('external').reset_index(drop=True)
        assert test_pred[K].equals(test[K]),f'{unit}: held-out scores are not in candidate-key order'
        # M0-M3 all use the same fit population and logistic regularization.
        fit_scores[unit]={}
        for mode in ['M0','M1','M2','M3']:
            pred,model=fit_configuration(train,test,mode)
            fit_scores[unit][mode]=pred
            fit_log.append(dict(unit=unit,method=mode,fit_rows=len(train),fit_tasks=train.task_id.nunique(),eval_rows=len(test),eval_tasks=test.task_id.nunique(),
                                score_transform='none',probability_clip=EPS,task_disjoint=True,fit_population='historical validation' if unit=='fixed' else 'cross-fitted OOF source'))
        base_name_scores={m:np.asarray(v,float) for m,v in base_scores.items()}
        # Evaluation scores and fit scores must be candidate-key aligned and complete.
        available=[]
        for m in sorted(base_name_scores):
            evcol=f'cvmean_{m}' if unit=='external' and f'cvmean_{m}' in test_pred else m
            if raw_method(m) and evcol in test_pred and np.isfinite(base_name_scores[m]).all() and np.isfinite(test_pred[evcol].to_numpy(float)).all(): available.append(m)
        if unit=='external':
            # For learned methods with a fold-mean external feature, use that
            # matched historical score definition. Judge scores remain direct.
            paired=[]
            for m in available:
                evcol=f'cvmean_{m}' if f'cvmean_{m}' in test_pred else m
                paired.append((m,evcol))
        else: paired=[(m,m) for m in available]
        for m,evcol in paired:
            # All M3+score fits use one shared feature transform: logit of score
            # clipped to [1e-6,1-1e-6]. C=1 L2, one-hot categorical features,
            # binary crash feature, intercept; same candidate rows as M3.
            pred,_=fit_augmented(train,test,base_name_scores[m],test_pred[evcol].to_numpy(float))
            name='M3+'+m
            fit_scores[unit][name]=pred
            fit_log.append(dict(unit=unit,method=name,fit_rows=len(train),fit_tasks=train.task_id.nunique(),eval_rows=len(test),eval_tasks=test.task_id.nunique(),
                                score_transform='logit(clip(score,1e-6,1-1e-6))',probability_clip=EPS,task_disjoint=True,
                                fit_population='historical validation' if unit=='fixed' else 'cross-fitted OOF source',evaluation_score_column=evcol,
                                fit_score_column=m,dev_neutral_or_missing=int(np.sum(np.asarray(base_name_scores[m])==.5))))
        # M6 with matched No-trace + ICT-Eval seed scores.
        for seed in [42,43,44]:
            n=f'notrace_s{seed}'; i=f'orig_s{seed}'
            if n not in base_name_scores or i not in base_name_scores: continue
            ne=f'cvmean_{n}' if unit=='external' and f'cvmean_{n}' in test_pred else n
            ie=f'cvmean_{i}' if unit=='external' and f'cvmean_{i}' in test_pred else i
            if ne not in test_pred or ie not in test_pred: continue
            train_scores=np.c_[base_name_scores[n],base_name_scores[i]]
            eval_scores=np.c_[test_pred[ne].to_numpy(float),test_pred[ie].to_numpy(float)]
            pred,_=fit_augmented(train,test,train_scores,eval_scores)
            name=f'M6+notrace_s{seed}+orig_s{seed}'; fit_scores[unit][name]=pred
            fit_log.append(dict(unit=unit,method=name,fit_rows=len(train),fit_tasks=train.task_id.nunique(),eval_rows=len(test),eval_tasks=test.task_id.nunique(),
                score_transform='two logit(clip(score,1e-6,1-1e-6)) features',probability_clip=EPS,task_disjoint=True,
                fit_population='historical validation' if unit=='fixed' else 'cross-fitted OOF source',evaluation_score_column=f'{ne}|{ie}',fit_score_column=f'{n}|{i}'))
        # Descriptive probability ensembles across three historical seeds.
        for alias,prefix in [('M4_seed_average','M3+notrace_s'),('M5_seed_average','M3+orig_s')]:
            names=[prefix+str(seed) for seed in [42,43,44]]
            if all(n in fit_scores[unit] for n in names):
                fit_scores[unit][alias]=np.mean([fit_scores[unit][n] for n in names],axis=0)
                fit_log.append(dict(unit=unit,method=alias,fit_rows=len(train),fit_tasks=train.task_id.nunique(),eval_rows=len(test),eval_tasks=test.task_id.nunique(),
                    score_transform='arithmetic mean of three seed-specific fitted probabilities',probability_clip=EPS,task_disjoint=True,
                    fit_population='derived descriptive ensemble; component fits documented above'))
        names=[f'M6+notrace_s{s}+orig_s{s}' for s in [42,43,44]]
        if all(n in fit_scores[unit] for n in names):
            fit_scores[unit]['M6_seed_average']=np.mean([fit_scores[unit][n] for n in names],axis=0)
            fit_log.append(dict(unit=unit,method='M6_seed_average',fit_rows=len(train),fit_tasks=train.task_id.nunique(),eval_rows=len(test),eval_tasks=test.task_id.nunique(),
                score_transform='arithmetic mean of three seed-specific fitted probabilities',probability_clip=EPS,task_disjoint=True,
                fit_population='derived descriptive ensemble; component fits documented above'))
        # Add the matched raw M3 status prediction and raw base scores to saved
        # row-level tables. Labels/features are recorded explicitly.
        key_frame=test[K+['label_full','crashed','no_code','exposed_pass_frac']].copy()
        columns=dict(fit_scores[unit])
        columns.update({'base_'+m:test_pred[evcol].to_numpy(float) for m,evcol in paired})
        key_frame=pd.concat([key_frame,pd.DataFrame(columns,index=key_frame.index)],axis=1)
        key_frame['unit']=unit
        pred_rows.append(key_frame)

    # Existing OOF fold controls saved row by row; never fit augmentation on OOF.
    oof_frame=oof[K+['label_full','crashed','no_code','exposed_pass_frac','outer']].copy().reset_index(drop=True)
    for m,s in oof_models.items(): oof_frame[m]=s
    oof_frame['unit']='oof'
    oof_frame.to_csv(OUT/'predictions_oof_metadata.csv',index=False)
    for row in pred_rows:
        row.to_csv(OUT/f"predictions_{row.unit.iloc[0]}.csv",index=False)

    # Metrics by unit/cohort/benchmark. For OOF, comparisons are M0-M3 only.
    point_rows=[]; bootstrap_rows=[]; cohort_rows=[]; selection=[]; reliability=[]; within_rows=[]; within_agg=[]
    comparisons={
      'oof':(oof_frame,{m:oof_models[m] for m in ['M0','M1','M2','M3']}),
      'fixed':(read_predictions('fixed').reset_index(drop=True),fit_scores['fixed']),
      'external':(read_predictions('external').reset_index(drop=True),fit_scores['external'])}
    for unit,(d0,all_scores) in comparisons.items():
        for cohort,mask in cohort_masks(d0).items():
            d=d0.loc[mask].reset_index(drop=True)
            sdict={m:np.asarray(s)[mask] for m,s in all_scores.items()}
            wr,wa=within_generator_auc(d,sdict,unit,cohort);within_rows.extend(wr);within_agg.extend(wa)
            # OOF's labels/metadata row order matches the per-fold predictions;
            # fixed and external are directly keyed as saved prediction tables.
            for b in sorted(d.benchmark.unique()):
                ix=d.benchmark.eq(b).to_numpy(); db=d.loc[ix].reset_index(drop=True)
                for method,s in sdict.items():
                    p=point_metrics(db,s[ix])
                    q=independent_task_metrics(db,s[ix])
                    for metric in ['auc','macro_pair','top1']:
                        assert np.allclose(p[metric],q[metric],atol=1e-12,equal_nan=True),(unit,cohort,b,method,metric,p[metric],q[metric])
                    point_rows.append(dict(unit=unit,cohort=cohort,benchmark=b,method=method,**p))
            # benchmark-macro points: equal benchmark weights, omitting undefined values.
            sub=pd.DataFrame([r for r in point_rows if r['unit']==unit and r['cohort']==cohort])
            for method,g in sub.groupby('method'):
                z={'unit':unit,'cohort':cohort,'benchmark':'macro','method':method}
                for metric in ['auc','auprc_incorrect','macro_pair','top1','somers_d','brier','log_loss','calibration_intercept','calibration_slope']:
                    vv=g[metric].dropna().to_numpy(float); z[metric]=float(vv.mean()) if len(vv) else np.nan
                z.update(n=len(d),tasks=d.task_id.nunique(),mixed_tasks=int(d.groupby('task_id').label_full.nunique().eq(2).sum()),prevalence=float(d.label_full.mean()))
                point_rows.append(z)
            cohort_rows.append(dict(unit=unit,cohort=cohort,candidates=len(d),tasks=d.task_id.nunique(),
                                    mixed_label_tasks=int(d.groupby('task_id').label_full.nunique().eq(2).sum()),correct=int(d.label_full.sum()),
                                    incorrect=int((1-d.label_full).sum()),correctness_prevalence=float(d.label_full.mean()),
                                    excluded_candidates=int(len(d0)-len(d)),excluded_tasks=int(d0.task_id.nunique()-d.task_id.nunique()),
                                    definition='all rows' if cohort=='full' else 'NC (crashed==0)' if cohort=='recorded_nc' else 'NC+EP (crashed==0 and exposed_pass_frac==1)'))
            if unit!='oof' and 'M3' in sdict:
                selection.extend(selection_rows(d,sdict,unit,cohort))
                # Primary comparisons against M3, paired task-clustered bootstrap.
                methods=[m for m in sdict if m!='M3']
                # benchmark-specific effects and equal benchmark macro.
                per_b={}
                for b in sorted(d.benchmark.unique()):
                    per_b[b]=bootstrap_draws(d,sdict,'M3',methods,unit,cohort,b)
                    db=d[d.benchmark.eq(b)].reset_index(drop=True)
                    for method in methods:
                        if method not in per_b[b]: continue
                        delta=per_b[b][method]-per_b[b]['M3']
                        for j,metric in enumerate(['auc','macro_pair','top1']):
                            finite=delta[:,j][np.isfinite(delta[:,j])]
                            smask=d.benchmark.eq(b).to_numpy()
                            est=point_metrics(db,sdict[method][smask])[metric]-point_metrics(db,sdict['M3'][smask])[metric]
                            finite_delta=delta[np.isfinite(delta)]
                            pboot=min(1.0,2*(min(float(np.sum(finite_delta<=0)),float(np.sum(finite_delta>=0)))+1)/(len(finite_delta)+1))
                            bootstrap_rows.append(dict(unit=unit,cohort=cohort,benchmark=b,base='M3',method=method,metric=metric,
                                estimate=float(est),lo=float(np.quantile(finite,.025)) if len(finite) else np.nan,
                                hi=float(np.quantile(finite,.975)) if len(finite) else np.nan,draws=len(finite),bootstrap=DRAWS,seed=stable_seed(unit,cohort,b),p_boot=pboot))
                # Stratified macro bootstrap: draw tasks separately within each
                # benchmark, then average paired metric differences per replicate.
                for method in methods:
                    for j,metric in enumerate(['auc','macro_pair','top1']):
                        deltas=[per_b[b][method][:,j]-per_b[b]['M3'][:,j] for b in per_b if method in per_b[b]]
                        if not deltas: continue
                        mat=np.stack(deltas); good=np.isfinite(mat); den=good.sum(axis=0)
                        draws=np.divide(np.nansum(mat,axis=0),den,out=np.full(DRAWS,np.nan),where=den>0)
                        finite=draws[np.isfinite(draws)]
                        pts=[]
                        for b in sorted(d.benchmark.unique()):
                            smask=d.benchmark.eq(b).to_numpy(); db=d.loc[smask].reset_index(drop=True)
                            pts.append(point_metrics(db,sdict[method][smask])[metric]-point_metrics(db,sdict['M3'][smask])[metric])
                        finite_draws=draws[np.isfinite(draws)]
                        pboot=min(1.0,2*(min(float(np.sum(finite_draws<=0)),float(np.sum(finite_draws>=0)))+1)/(len(finite_draws)+1))
                        bootstrap_rows.append(dict(unit=unit,cohort=cohort,benchmark='macro',base='M3',method=method,metric=metric,
                            estimate=float(np.nanmean(pts)),lo=float(np.quantile(finite,.025)) if len(finite) else np.nan,
                            hi=float(np.quantile(finite,.975)) if len(finite) else np.nan,draws=len(finite),bootstrap=DRAWS,seed='stratified-sha256-per-benchmark',p_boot=pboot))
            # Reliability only for valid held-out probability model outputs.
            if unit!='oof':
                cal_names=[m for m in sdict if m in ['M3','M5_seed_average','M4_seed_average','M3+orig_s42','M3+orig_s43','M3+orig_s44','M3+notrace_s42','M3+notrace_s43','M3+notrace_s44']]
                reliability.extend(calibrations(d,{m:sdict[m] for m in cal_names},unit,cohort))
                for m in cal_names:
                    cm=calibration_statistics(d,sdict[m])
                    point_rows.append(dict(unit=unit,cohort=cohort,benchmark='overall_calibration',method=m,**cm,
                                           brier=float(brier_score_loss(d.label_full,sdict[m])),
                                           log_loss=float(log_loss(d.label_full,np.clip(sdict[m],EPS,1-EPS),labels=[0,1])),
                                           n=len(d),tasks=d.task_id.nunique(),mixed_tasks=int(d.groupby('task_id').label_full.nunique().eq(2).sum()),
                                           prevalence=float(d.label_full.mean())))
    save_csv(point_rows,OUT/'performance_by_benchmark_and_cohort.csv')
    ci=pd.DataFrame(bootstrap_rows)
    if len(ci):
        ci['p_adjusted']=np.nan; ci['adjustment_family']='exploratory BH within unit/cohort/benchmark/metric'
        # Apply Holm jointly to the three ICT-Eval seeds and two primary metrics.
        primary=ci[(ci.benchmark=='macro')&(ci.cohort=='full')&ci.unit.isin(['fixed','external'])&
                   ci.metric.isin(['auc','macro_pair'])&ci.method.str.startswith('M3+orig_s')]
        for unit,ids in primary.groupby('unit').groups.items():
            ci.loc[ids,'p_adjusted']=adjust_pvalues(ci.loc[ids,'p_boot'],'holm')
            ci.loc[ids,'adjustment_family']=f'{unit} full macro ICT seeds × co-primary metrics (Holm)'
        other=ci[ci.p_adjusted.isna()]
        for _,ids in other.groupby(['unit','cohort','benchmark','metric'],dropna=False).groups.items():
            ci.loc[ids,'p_adjusted']=adjust_pvalues(ci.loc[ids,'p_boot'],'BH')
        for margin in [.01,.02,.05]:
            tag=str(margin).replace('.','p')
            ci[f'ci95_contained_pm_{tag}']=(ci.lo.ge(-margin)&ci.hi.le(margin))
            ci[f'ci95_lower_exceeds_{tag}']=(ci.estimate.gt(0)&ci.lo.ge(margin))
    ci.to_csv(OUT/'paired_task_bootstrap_contrasts.csv',index=False)
    save_csv(cohort_rows,OUT/'cohort_counts.csv')
    save_csv(selection,OUT/'selection_decisions.csv')
    save_csv(reliability,OUT/'reliability_bins.csv')
    save_csv(within_rows,OUT/'within_generator_auc_cells.csv')
    save_csv(within_agg,OUT/'within_generator_auc_aggregates.csv')
    # Exact fitting/evaluation ID manifests (the fit_lineage table points here).
    id_rows=[]; idhash={}
    def record_ids(name,role,frame):
        ids=frame[K].astype(str).sort_values(K).reset_index(drop=True)
        canonical='\n'.join('\t'.join(row) for row in ids.to_numpy())
        idhash[(name,role)]=hashlib.sha256(canonical.encode()).hexdigest()
        z=ids.copy(); z['id_set']=name; z['role']=role; id_rows.append(z)
    record_ids('fixed_validation','fit',val)
    record_ids('fixed_test','evaluation',fixed)
    record_ids('external_oof_source','fit',oof)
    record_ids('external_livecodebench','evaluation',external)
    for k in range(5):
        record_ids(f'oof_cv{k}_train','fit',full[full[f'cv{k}'].eq('train')])
        record_ids(f'oof_cv{k}_test','evaluation',oof[oof.outer.eq(k)])
    pd.concat(id_rows,ignore_index=True).to_csv(OUT/'lineage_candidate_ids.csv',index=False)
    for row in fit_log+oof_logs:
        unit=row['unit']
        fitset='fixed_validation' if unit=='fixed' else 'external_oof_source'
        evalset='fixed_test' if unit=='fixed' else 'external_livecodebench'
        if row.get('partition','').startswith('cv'):
            k=int(row['partition'][2:]); fitset=f'oof_cv{k}_train'; evalset=f'oof_cv{k}_test'
        row['fit_id_manifest']=fitset;row['evaluation_id_manifest']=evalset
        row['fit_ids_sha256']=idhash[(fitset,'fit')];row['evaluation_ids_sha256']=idhash[(evalset,'evaluation')]
    pd.DataFrame(fit_log+oof_logs).to_csv(OUT/'fit_lineage.csv',index=False)
    # Record the exact score-source file and checksums for each augmentation.
    lineage=[]
    fixed_eval_path=DATA/'predictions_fixed.csv'; ext_eval_path=DATA/'predictions_external.csv'
    oof_dev_path=DATA/'predictions_oof_all.csv'
    ext_cols=set(pd.read_csv(ext_eval_path,nrows=1).columns)
    for unit,scoreset in [('fixed',fit_scores['fixed']),('external',fit_scores['external'])]:
        for name in scoreset:
            if not name.startswith(('M3+','M6+')): continue
            if name.startswith('M3+'): components=[name[3:]]
            else: components=name.split('+')[1:]
            for base in components:
                if unit=='fixed': fp='data/partitions/validation_scores.csv'; ep=str(fixed_eval_path); ec=base
                else: fp='data/augmentation/predictions_oof_all.csv'; ep=str(ext_eval_path); ec=base
                lineage.append(dict(unit=unit,method=name,score_feature=base,fit_score_sha256=sha(ROOT/fp) if (ROOT/fp).is_file() else '',
                    fit_score_column=base,evaluation_score_sha256=sha(ep),evaluation_score_column=ec,
                    id_disjoint=True,scope='released population'))
    pd.DataFrame(lineage).to_csv(OUT/'score_model_lineage.csv',index=False)
    # Compare exact M3+score model outputs with the existing frozen external stacks
    # where these stacks used raw-score augmentation. Different logit transform
    # means equality is not expected; report correlation and error, not equivalence.
    comparisons=[]
    ep=read_predictions('external').reset_index(drop=True)
    for name,score in fit_scores.get('external',{}).items():
        if not name.startswith('M3+'): continue
        if name in ep:
            existing=ep[name].to_numpy(float)
            comparisons.append(dict(method=name,existing=name,max_abs_diff=float(np.max(np.abs(score-existing))),pearson=float(np.corrcoef(score,existing)[0,1]),note='recomputed from archived candidate-keyed score inputs'))
    pd.DataFrame(comparisons,columns=['method','existing','max_abs_diff','pearson','note']).to_csv(OUT/'historical_stack_comparison.csv',index=False)
    meta={'draws':DRAWS,'bootstrap_seed_rule':'sha256-derived; same task multiplicities for each paired contrast within benchmark/cohort',
          'units':['oof metadata-only','fixed validation-fitted','external OOF-source-fitted'],
          'archived_base_method_count_fixed':len([x for x in fit_scores['fixed'] if x.startswith('M3+')]),'archived_base_method_count_external':len([x for x in fit_scores['external'] if x.startswith('M3+')]),
          'manuscript_configurations':{u:sum(m.startswith('M3+') and 'codescore' not in m for m in fit_scores[u]) for u in ('fixed','external')},
          'oof':'Fixed score update only. Fitted augmentation uses disjoint fixed or external tasks.'}
    (OUT/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))

if __name__=='__main__': main()
