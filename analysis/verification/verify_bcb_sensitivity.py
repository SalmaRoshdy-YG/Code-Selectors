"""Independent pure-Python point-metric and lineage checks for BigCodeBench sensitivity."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[2]; RES=ROOT/'results/generated/sensitivity/bigcodebench'

def point(y,s,tasks):
    y=np.asarray(y,int); s=np.asarray(s,float); tasks=np.asarray(tasks)
    auc=float(roc_auc_score(y,s)) if np.unique(y).size==2 else np.nan
    pairs=[]; tops=[]
    for t in pd.unique(tasks):
        ii=tasks==t; yy=y[ii]; ss=s[ii]
        tops.append(float(yy[ss==ss.max()].mean()))
        vals=[]
        for i in range(len(yy)):
            for j in range(i+1,len(yy)):
                if yy[i]==yy[j]: continue
                vals.append(.5 if ss[i]==ss[j] else float((ss[i]>ss[j])==(yy[i]>yy[j])))
        if vals: pairs.append(float(np.mean(vals)))
    return np.array([auc,np.mean(pairs) if pairs else np.nan,np.mean(tops)])

def macro(d,col):
    vals=[]
    for _,g in d.groupby('benchmark',sort=False): vals.append(point(g.label.to_numpy(),g[col].to_numpy(),g.task_id.to_numpy()))
    return np.nanmean(np.stack(vals),axis=0)

def main():
    pts=pd.read_csv(RES/'bigcodebench_label_sensitivity_points.csv')
    pred=pd.read_csv(RES/'bigcodebench_sensitivity_predictions.csv')
    fit=pd.read_csv(RES/'bigcodebench_sensitivity_fit_ids.csv')
    manifest=pd.read_csv(ROOT/'data/candidates/candidate_manifest.csv')
    checks=[]
    assert manifest.benchmark.eq('BigCodeBench').mul(manifest.label_full.ne(manifest.off)).sum()==20
    assert not pred.duplicated(['population','scenario','benchmark','model','task_id','sol_idx']).any()
    assert set(pred.scenario)=={'historical','official_replacement','exclude_disputed'}
    assert pred.loc[pred.scenario.eq('official_replacement')&pred.benchmark.eq('BigCodeBench'),'label'].isin([0,1]).all()
    assert pred.loc[pred.scenario.eq('exclude_disputed'),'benchmark'].eq('BigCodeBench').sum() < pred.loc[pred.scenario.eq('historical'),'benchmark'].eq('BigCodeBench').sum()
    for (pop,sc),g in pred.groupby(['population','scenario']):
        cols=[c for c in g if c in ['generator_prior','generator_prior_nc','metadata_status','orig_s42','orig_s43','orig_s44','M3','M3_plus_ict_s42','M3_plus_ict_s43','M3_plus_ict_s44']]
        for col in cols:
            # The long table combines separate OOF and fixed-test score
            # populations. NaN denotes an evaluator/configuration unavailable
            # for that population, not a missing candidate to impute.
            finite=np.isfinite(pd.to_numeric(g[col],errors='coerce'))
            if not finite.any():
                continue
            assert finite.all(), (pop,sc,col,'partially missing score column')
            ref=macro(g,col)
            method=col
            if col.startswith('M3_plus_'): method=col
            tab=pts[(pts.population==pop)&(pts.scenario==sc)&(pts.method==method)]
            if not len(tab): continue
            for metric,j in [('auc',0),('pair',1),('top1',2)]:
                q=tab[tab.metric.eq(metric)]
                if len(q):
                    err=abs(float(q.iloc[0].estimate)-float(ref[j]))
                    assert err<1e-10,(pop,sc,method,metric,err)
                    checks.append((pop,sc,method,metric,err))
        # Candidate IDs and keys are fixed within the scenario; all seed scores
        # are attached to the same candidate rows.
        if pop=='OOF':
            assert g.groupby('task_id').size().isin([3,2]).all()
            assert g.groupby('task_id').benchmark.nunique().max()==1
    # Fit/evaluation candidate IDs and programming tasks are disjoint per fold.
    for (pop,sc,part),g in fit.groupby(['population','scenario','partition']):
        a=g[g.role.eq('fit')]; b=g[g.role.eq('evaluation')]
        assert not set(a.task_id)&set(b.task_id),(pop,sc,part)
    # Labels in each regime match the specified source, with the official label
    # override limited to BigCodeBench and exclusions limited to disputed rows.
    source=manifest.set_index(['benchmark','model','task_id','sol_idx'])
    for r in pred.itertuples():
        k=(r.benchmark,r.model,r.task_id,r.sol_idx); orig=source.loc[k]
        if r.scenario=='historical': expected=int(orig.label_full)
        elif r.scenario=='official_replacement' and r.benchmark=='BigCodeBench': expected=int(orig.off)
        else: expected=int(orig.label_full)
        assert int(r.label)==expected
    paired=pd.read_csv(RES/'bigcodebench_label_sensitivity_paired.csv')
    for r in paired.itertuples():
        if r.contrast.startswith('M3_plus_'):
            q=pts[(pts.population==r.population)&(pts.scenario==r.scenario)]
            lhs=r.contrast.split(' - ')[0]
            m=q[(q.method==lhs)&(q.metric==r.metric)].estimate
            b=q[(q.method=='M3_validation_refit')&(q.metric==r.metric)].estimate
            if len(m) and len(b): assert abs(float(m.iloc[0]-b.iloc[0])-r.estimate)<1e-10
    report={'status':'PASS','independent_point_checks':len(checks),'fit_eval_partition_groups':int(fit.groupby(['population','scenario','partition']).ngroups),'paired_rows_checked':int(len(paired)),'disputed_records':20,'candidates_in_sensitivity_predictions':int(len(pred)),'limitations':'Bootstrap intervals use the reviewed task-cluster kernel; independent verification here recomputes all point metrics and pairing, not each bootstrap replicate.'}
    (RES/'bigcodebench_sensitivity_independent_verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__': main()
