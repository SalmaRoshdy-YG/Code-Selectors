"""Targeted BigCodeBench label sensitivity over frozen candidate scores.

Refits only inexpensive sklearn metadata/score models. No neural model or
candidate execution is run. Outputs are written within this package.
"""
from pathlib import Path
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.special import expit, logit

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/sensitivity/bigcodebench'
OUT=ROOT/'results/generated/sensitivity/bigcodebench'
OUT.mkdir(exist_ok=True)
KEY=['benchmark','model','task_id','sol_idx']
DRAWS=10_000
SEED=260412
KERNEL=Path(os.environ.get('CLUSTER_LIB',ROOT/'analysis/metrics/libcluster.so'))
if not KERNEL.exists():
    subprocess.run(['g++','-O3','-shared','-fPIC',str(ROOT/'analysis'/'metrics'/'cluster.cpp'),'-o',str(KERNEL)],check=True)
os.environ['CLUSTER_LIB']=str(KERNEL)
sys.path.insert(0,str(ROOT))
from src.metrics import cluster

def task_stats(y,s):
    out=[]
    for i in range(0,len(y),3):
        yy=y[i:i+3]; ss=s[i:i+3]
        eligible=(yy.min()!=yy.max())
        credit=np.mean([(.5 if ss[a]==ss[b] else float((ss[a]>ss[b])==(yy[a]>yy[b])))
                         for a in range(len(yy)) for b in range(a+1,len(yy)) if yy[a]!=yy[b]]) if eligible else np.nan
        top=float(yy[ss==ss.max()].mean())
        out.append((credit,top,eligible))
    return np.asarray(out,float)

def weighted_auc(y,s,w):
    # Weighted Mann-Whitney statistic with tied scores receiving half credit.
    order=np.argsort(s,kind='mergesort'); ss=s[order]; yy=y[order]; ww=w[order]
    _,starts=np.unique(ss,return_index=True)
    pos=np.add.reduceat(ww*yy,starts); neg=np.add.reduceat(ww*(1-yy),starts)
    below=np.cumsum(neg)-neg
    den=pos.sum()*neg.sum()
    return float(np.sum(pos*(below+.5*neg))/den) if den>0 else np.nan

def metrics(y,s,task_ids,benchmarks, draws=DRAWS, seed=SEED):
    rng=np.random.default_rng(seed); by=[]
    for b in pd.unique(benchmarks):
        mask=np.asarray(benchmarks)==b; yy=y[mask]; ss=s[mask]; taskarr=np.asarray(task_ids)[mask]
        pid,tids=pd.factorize(taskarr,sort=True); nt=len(tids)
        wdraw=rng.multinomial(nt,np.full(nt,1/nt),size=draws)
        ddraw,_,_,_=cluster(yy.astype(float),ss.astype(float),pid.astype(np.int32),wdraw.astype(np.int32))
        pdraw,_,_,_=cluster(yy.astype(float),ss.astype(float),pid.astype(np.int32),np.ones((1,nt),dtype=np.int32))
        by.append((ddraw,pdraw[0]))
    result={}
    for j,name in enumerate(['auc','pair','top1']):
        est=float(np.nanmean([v[1][j] for v in by])); arr=np.nanmean(np.stack([v[0][:,j] for v in by]),axis=0)
        result[name]=(est,float(np.nanquantile(arr,.025)),float(np.nanquantile(arr,.975)))
    return result

def paired_delta(y,a,b,task_ids,benchmarks,draws=DRAWS,seed=SEED):
    """Equal-benchmark paired bootstrap for score a minus score b."""
    rng=np.random.default_rng(seed); diffs=[[],[],[]]; estimates=[[],[],[]]
    for bench in pd.unique(benchmarks):
        bm=np.asarray(benchmarks)==bench; yy=y[bm]; aa=a[bm]; bb=b[bm]; tt=np.asarray(task_ids)[bm]
        pid,tasks=pd.factorize(tt,sort=True); nt=len(tasks)
        w=rng.multinomial(nt,np.full(nt,1/nt),size=draws)
        draws_a,_,_,_=cluster(yy.astype(float),aa.astype(float),pid.astype(np.int32),w.astype(np.int32))
        draws_b,_,_,_=cluster(yy.astype(float),bb.astype(float),pid.astype(np.int32),w.astype(np.int32))
        one=np.ones((1,nt),dtype=np.int32)
        points_a=cluster(yy.astype(float),aa.astype(float),pid.astype(np.int32),one)[0][0]
        points_b=cluster(yy.astype(float),bb.astype(float),pid.astype(np.int32),one)[0][0]
        for j in range(3):
            estimates[j].append(points_a[j]-points_b[j]); diffs[j].append(draws_a[:,j]-draws_b[:,j])
    out={}
    for j,name in enumerate(['auc','pair','top1']):
        dd=np.nanmean(np.stack(diffs[j]),axis=0); out[name]=(float(np.nanmean(estimates[j])),float(np.nanquantile(dd,.025)),float(np.nanquantile(dd,.975)))
    return out

def paired_seedmean_delta(y,score_cols,baseline,df):
    """Bootstrap the arithmetic mean of seed-specific metric contrasts."""
    rng=np.random.default_rng(SEED); diff_draws=[[],[],[]]; point_diffs=[[],[],[]]
    for bench in pd.unique(df.benchmark):
        bm=df.benchmark.to_numpy()==bench; yy=y[bm]; tt=df.task_id.to_numpy()[bm]
        pid,tasks=pd.factorize(tt,sort=True); nt=len(tasks); w=rng.multinomial(nt,np.full(nt,1/nt),size=DRAWS).astype(np.int32)
        b=np.asarray(baseline)[bm]; bdraw,_,_,_=cluster(yy.astype(float),b.astype(float),pid.astype(np.int32),w)
        bpoint=cluster(yy.astype(float),b.astype(float),pid.astype(np.int32),np.ones((1,nt),dtype=np.int32))[0][0]
        per_seed=[]; point_seed=[]
        for col in score_cols:
            s=df[col].to_numpy(float)[bm]
            sd,_,_,_=cluster(yy.astype(float),s.astype(float),pid.astype(np.int32),w)
            sp=cluster(yy.astype(float),s.astype(float),pid.astype(np.int32),np.ones((1,nt),dtype=np.int32))[0][0]
            per_seed.append(sd-bdraw); point_seed.append(sp-bpoint)
        mean_d=np.mean(np.stack(per_seed),axis=0); mean_p=np.mean(np.stack(point_seed),axis=0)
        for j in range(3): diff_draws[j].append(mean_d[:,j]); point_diffs[j].append(mean_p[j])
    return {name:(float(np.mean(point_diffs[j])),float(np.quantile(np.mean(np.stack(diff_draws[j]),axis=0),.025)),float(np.quantile(np.mean(np.stack(diff_draws[j]),axis=0),.975))) for j,name in enumerate(['auc','pair','top1'])}

def refit_logit(train,test,label_col,score_col=None):
    enc=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
    a=enc.fit_transform(train[['model','benchmark']]); b=enc.transform(test[['model','benchmark']])
    a=np.c_[a,train.crashed.to_numpy(float)]; b=np.c_[b,test.crashed.to_numpy(float)]
    if score_col:
        a=np.c_[a,logit(np.clip(train[score_col].to_numpy(float),1e-6,1-1e-6))]
        b=np.c_[b,logit(np.clip(test[score_col].to_numpy(float),1e-6,1-1e-6))]
    mdl=LogisticRegression(C=1.0,max_iter=1000,tol=1e-9).fit(a,train[label_col].astype(int))
    return expit(mdl.decision_function(b))

def prepare_scenarios(man):
    disputed=(man.benchmark.eq('BigCodeBench') & man.label_full.ne(man.off))
    assert disputed.sum()==20
    sc={}
    for name in ['historical','official_replacement','exclude_disputed']:
        d=man.copy()
        d['label']=d.label_full.astype(int)
        if name=='official_replacement': d.loc[d.benchmark.eq('BigCodeBench'),'label']=d.loc[d.benchmark.eq('BigCodeBench'),'off'].astype(int)
        d['disputed']=disputed
        if name=='exclude_disputed': d=d.loc[~disputed].copy()
        sc[name]=d
    return sc

def scenario_oof(d,name):
    pred=pd.read_csv(ROOT/'data/augmentation/predictions_oof_all.csv')
    x=d.merge(pred[KEY+['orig_s42','orig_s43','orig_s44']],on=KEY,validate='1:1')
    out=[]
    for fold in range(5):
        tr=x[f'cv{fold}'].eq('train'); te=x[f'cv{fold}'].eq('test')
        train=x.loc[tr].copy(); test=x.loc[te].copy()
        assert set(train.task_id).isdisjoint(test.task_id)
        # fold-specific generator prior learned on training labels only
        pri=train.groupby('model').label.mean()
        test['generator_prior']=test.model.map(pri).astype(float)
        test['generator_prior_nc']=test.generator_prior*(1-test.crashed)
        test['metadata_status']=refit_logit(train,test,'label')
        for col in ['orig_s42','orig_s43','orig_s44']:
            test[col+'_raw']=test[col]
        out.append(test)
    z=pd.concat(out,ignore_index=True)
    z['ict_mean']=z[['orig_s42','orig_s43','orig_s44']].mean(axis=1)
    methods=['generator_prior','generator_prior_nc','metadata_status','orig_s42','orig_s43','orig_s44']
    rows=[]; effects=[]
    for col in methods:
        r=metrics(z.label.to_numpy(int),z[col].to_numpy(float),z.task_id.to_numpy(),z.benchmark.to_numpy())
        for m,(v,lo,hi) in r.items(): rows.append(dict(population='OOF',scenario=name,method=col,metric=m,estimate=v,ci_low=lo,ci_high=hi,candidates=len(z),tasks=z.task_id.nunique(),disputed_removed=int(name=='exclude_disputed')*20))
    for base in ['generator_prior','generator_prior_nc','metadata_status']:
        for col in ['orig_s42','orig_s43','orig_s44']:
            de=paired_delta(z.label.to_numpy(int),z[col].to_numpy(float),z[base].to_numpy(float),z.task_id.to_numpy(),z.benchmark.to_numpy())
            for met,(v,lo,hi) in de.items(): effects.append(dict(population='OOF',scenario=name,contrast=f'{col} - {base}',metric=met,estimate=v,ci_low=lo,ci_high=hi,candidates=len(z),tasks=z.task_id.nunique(),bootstrap_replicates=DRAWS,paired=True))
        sm=paired_seedmean_delta(z.label.to_numpy(int),['orig_s42','orig_s43','orig_s44'],z[base].to_numpy(float),z)
        for met,(v,lo,hi) in sm.items(): effects.append(dict(population='OOF',scenario=name,contrast=f'ICT mean-of-seed metrics - {base}',metric=met,estimate=v,ci_low=lo,ci_high=hi,candidates=len(z),tasks=z.task_id.nunique(),bootstrap_replicates=DRAWS,paired=True,seed='mean of 3 metric contrasts'))
    return z,rows,effects

def scenario_fixed(d,name):
    meta=pd.read_csv(DATA/'fixed_meta_score_input.csv')
    x=d.merge(meta,on=KEY,validate='1:1')
    train=x[x.release_split.eq('val')].copy(); test=x[x.release_split.eq('test')].copy()
    if name=='exclude_disputed':
        train=train.loc[~train.disputed].copy(); test=test.loc[~test.disputed].copy()
    assert set(train.task_id).isdisjoint(test.task_id)
    rows=[]; effects=[]; predtest=test[KEY+['label']].copy()
    for seed in ['ict_s42','ict_s43','ict_s44']:
        base=refit_logit(train,test,'label')
        augmented=refit_logit(train,test,'label',seed)
        predtest['M3']=base; predtest[f'M3_plus_{seed}']=augmented
        for method,score in [('M3_validation_refit',base),(f'M3_plus_{seed}',augmented)]:
            r=metrics(test.label.to_numpy(int),score,test.task_id.to_numpy(),test.benchmark.to_numpy())
            for m,(v,lo,hi) in r.items(): rows.append(dict(population='fixed-test',scenario=name,method=method,seed=seed,metric=m,estimate=v,ci_low=lo,ci_high=hi,candidates=len(test),tasks=test.task_id.nunique(),disputed_removed=(N_DISPUTED_TEST if name=='exclude_disputed' else 0)))
        de=paired_delta(test.label.to_numpy(int),augmented,base,test.task_id.to_numpy(),test.benchmark.to_numpy())
        for m,(v,lo,hi) in de.items(): effects.append(dict(population='fixed-test',scenario=name,contrast=f'M3_plus_{seed} - M3_validation_refit',seed=seed,metric=m,estimate=v,ci_low=lo,ci_high=hi,candidates=len(test),tasks=test.task_id.nunique(),bootstrap_replicates=DRAWS,paired=True))
    return rows,effects,predtest

def main():
    man=pd.read_csv(ROOT/'data/candidates/candidate_manifest.csv')
    scen=prepare_scenarios(man)
    global N_DISPUTED_TEST
    N_DISPUTED_TEST=int((man.benchmark.eq('BigCodeBench')&man.label_full.ne(man.off)&man.split.eq('test')).sum())
    outputs=[]; effects=[]; points=[]; lineage=[]; row_predictions=[]; fit_ids=[]
    for name,d in scen.items():
        # OOF reevaluations and label-sensitive refitting of cheap baselines.
        z,rr,ee=scenario_oof(d,name); outputs.extend(rr); effects.extend(ee)
        predcols=KEY+['label','outer','generator_prior','generator_prior_nc','metadata_status','orig_s42','orig_s43','orig_s44']
        q=z[predcols].copy(); q['scenario']=name; q['population']='OOF'; row_predictions.append(q)
        fr,fe,ft=scenario_fixed(d,name); outputs.extend(fr); effects.extend(fe)
        for fold in range(5):
            tr=z[f'cv{fold}'].eq('train'); te=z[f'cv{fold}'].eq('test')
            for role,frame in [('fit',z.loc[tr]),('evaluation',z.loc[te])]:
                for r in frame[KEY].itertuples(index=False,name=None): fit_ids.append(dict(population='OOF',scenario=name,partition=fold,role=role,benchmark=r[0],model=r[1],task_id=r[2],sol_idx=r[3]))
        for role,frame in [('fit',d.loc[d.split.eq('val')]),('evaluation',d.loc[d.split.eq('test')])]:
            for r in frame[KEY].itertuples(index=False,name=None): fit_ids.append(dict(population='fixed-test',scenario=name,partition='validation-fit',role=role,benchmark=r[0],model=r[1],task_id=r[2],sol_idx=r[3]))
        fx=ft[KEY+['label','M3','M3_plus_ict_s42','M3_plus_ict_s43','M3_plus_ict_s44']].copy(); fx['scenario']=name; fx['population']='fixed-test'; row_predictions.append(fx)
        # The prespecified historical summary averages metric estimates over
        # the three saved seeds; it is not a raw-score ensemble.
        for metric in ['auc','pair','top1']:
            sel=[r for r in rr if r['method'] in ['orig_s42','orig_s43','orig_s44'] and r['metric']==metric]
            outputs.append(dict(population='OOF',scenario=name,method='ICT-Eval (mean of seed metrics)',metric=metric,estimate=float(np.mean([r['estimate'] for r in sel])),ci_low=np.nan,ci_high=np.nan,candidates=sel[0]['candidates'],tasks=sel[0]['tasks'],disputed_removed=sel[0]['disputed_removed']))
        # Record evaluation membership to check task disjointness.
        for fold,g in z.groupby('outer'):
            lineage.append(dict(population='OOF',scenario=name,fold=int(fold),train_tasks=int(d.loc[d[f'cv{int(fold)}'].eq('train'),'task_id'].nunique()),eval_tasks=g.task_id.nunique(),eval_candidates=len(g),task_disjoint=not bool(set(d.loc[d[f'cv{int(fold)}'].eq('train'),'task_id'])&set(g.task_id)),label_policy=name))
    pd.DataFrame(outputs).to_csv(OUT/'bigcodebench_label_sensitivity_points.csv',index=False)
    pd.DataFrame(effects).to_csv(OUT/'bigcodebench_label_sensitivity_paired.csv',index=False)
    pd.concat(row_predictions,ignore_index=True).to_csv(OUT/'bigcodebench_sensitivity_predictions.csv',index=False)
    pd.DataFrame(fit_ids).to_csv(OUT/'bigcodebench_sensitivity_fit_ids.csv',index=False)
    pd.DataFrame(lineage).to_csv(OUT/'bigcodebench_sensitivity_lineage.csv',index=False)
    (OUT/'bigcodebench_sensitivity_manifest.json').write_text(json.dumps({'source':'data/candidates/candidate_manifest.csv, data/augmentation/predictions_oof_all.csv, data/sensitivity/bigcodebench/fixed_meta_score_input.csv','disputed_records':20,'bootstrap_replicates':DRAWS,'bootstrap_seed':SEED,'task_clustered':True,'populations':'OOF plus fixed-test RQ3 fitted augmentation; external LiveCodeBench is unaffected by BCB label substitution','methods':['OOF Generator success rate, Combined rule, Logistic M3, ICT-Eval seeds','fixed validation-fitted M3 and M3+ICT score for each seed'],'notes':'Equal-benchmark macro; cluster resampling stratified within benchmark. Cheap fixed augmentation models refit under changed validation labels. Exclusion is at disputed-candidate level, not whole-task level.'},indent=2))
    print('saved',len(outputs),'metric rows; scenarios',list(scen))

if __name__=='__main__': main()
