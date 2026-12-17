#!/usr/bin/env python3
"""Verify package integrity, analysis invariants, and regenerated headline tables."""
from pathlib import Path
import hashlib, json, subprocess, sys, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parent
passed=[];failed=[]
def check(name,condition,detail=''):
    (passed if bool(condition) else failed).append({'check':name,'detail':str(detail)})
def reference_points(y,s,tasks):
    y=np.asarray(y,int); s=np.asarray(s,float); tasks=np.asarray(tasks,str)
    auc=roc_auc_score(y,s) if np.unique(y).size==2 else np.nan
    pairs=[]; tops=[]
    for t in pd.unique(tasks):
        q=tasks==t; yy=y[q]; ss=s[q]
        tops.append(float(yy[ss==ss.max()].mean()))
        vals=[]
        for i in range(len(yy)):
            for j in range(i+1,len(yy)):
                if yy[i]==yy[j]: continue
                vals.append(.5 if ss[i]==ss[j] else float((ss[i]>ss[j])==(yy[i]>yy[j])))
        if vals: pairs.append(float(np.mean(vals)))
    return np.array([auc,np.mean(pairs) if pairs else np.nan,np.mean(tops)])
def check_manuscript():
    """Independently reconstruct paper comparisons from the archived full results."""
    out=ROOT/'results/generated'
    ref=ROOT/'results/reference'
    ranks=pd.read_csv(out/'rq2/metric_rank_correlations.csv')
    effects=pd.read_csv(out/'tables/rq3_all_paired_effects.csv')
    counts=pd.read_csv(out/'tables/rq3_direction_counts.csv')
    points=pd.read_csv(ref/'paper_metric_dependent_ranks.csv',float_precision='round_trip')
    points=points[~points.method.str.contains('codescore',case=False)]
    points.metric=points.metric.replace({'auc':'auroc','macro_pair':'pair_accuracy'})
    for (unit,cohort),g in points.groupby(['unit','cohort']):
        wide=g.pivot(index='method',columns='metric',values='value')
        rows=ranks[(ranks.unit==unit)&(ranks.cohort==cohort)]
        pairs={frozenset([r.metric_a,r.metric_b]) for r in rows.itertuples()}
        valid=len(rows)==len(pairs)==len(wide.columns)*(len(wide.columns)-1)//2
        for r in rows.itertuples():
            x,y=wide[r.metric_a],wide[r.metric_b]
            valid &= r.n_configurations==(x.notna()&y.notna()).sum()
            for stat in ['spearman','kendall']:
                valid &= np.isclose(getattr(r,stat),x.corr(y,method=stat),atol=1e-12,rtol=0,equal_nan=True)
        check(f'RQ2 {unit} {cohort} correlations match restricted archived scores',valid,len(wide))

    contrasts=pd.read_csv(ref/'primary_rq3_paired_task_bootstrap_contrasts.csv')
    family=contrasts.query("benchmark=='macro' and cohort=='full' and base=='M3'").copy()
    family=family[~family.method.str.contains('codescore',case=False)]
    labels={'auc':'AUROC','macro_pair':'Pairwise accuracy','top1':'Top-1 accuracy'}
    check('RQ3 manuscript groups complete',len(counts)==family.groupby(['unit','metric']).ngroups
          and len(effects)==family.method.str.startswith('M3+').sum())
    for (unit,metric),g in family.groupby(['unit','metric']):
        # Holm rows retain the reference adjustment. Compute BH via reverse cumulative minima.
        adjusted=g.p_adjusted.copy()
        p=g.loc[~g.adjustment_family.str.contains('Holm'),'p_boot'].dropna().sort_values()
        scaled=p*len(p)/np.arange(1,len(p)+1)
        adjusted.loc[p.index]=scaled.iloc[::-1].cummin().clip(upper=1)
        expected=g.assign(p_adjusted=adjusted)
        expected=expected[expected.method.str.startswith('M3+')].set_index('method').sort_index()
        actual=effects[(effects.unit==unit)&(effects.metric==metric)].set_index('method').sort_index()
        check(f'RQ3 {unit} {metric} methods, effects and corrections',actual.index.equals(expected.index)
              and np.allclose(actual[['estimate','p_adjusted']],expected[['estimate','p_adjusted']],
                              atol=1e-10,rtol=0,equal_nan=True),len(actual))
        pos=expected.estimate.gt(1e-12)
        neg=expected.estimate.lt(-1e-12)
        sig=expected.p_adjusted.lt(.05)
        row=counts[(counts.unit==unit)&(counts.metric==labels[metric])]
        values=dict(configurations=len(expected),positive=pos.sum(),negative=neg.sum(),
                    zero=(~(pos|neg)).sum(),holm_or_bh_significant=sig.sum(),
                    significant_positive=(sig&pos).sum(),significant_negative=(sig&neg).sum())
        check(f'RQ3 {unit} {metric} direction and significance counts',
              row[list(values)].to_dict('records')==[values],list(map(int,values.values())))

def portable_output(path):
    """Validate regenerated files whose bytes can vary by platform or run."""
    name=str(path.relative_to(ROOT/'results/generated'))
    # These fitted values vary with the platform's numerical libraries. Compare
    # them to the immutable reference, retaining the stricter tests in main().
    references={
        'rq3/predictions_fixed.csv':'primary_rq3_predictions_fixed.csv',
        'rq3/predictions_external.csv':'primary_rq3_predictions_external.csv',
        'rq3/predictions_oof_metadata.csv':'primary_rq3_predictions_oof_metadata.csv',
        'rq3/reliability_bins.csv':'primary_rq3_reliability_bins.csv',
        'rq3/performance_by_benchmark_and_cohort.csv':'paper_rq3_all_performance.csv',
        'sensitivity/bigcodebench/bigcodebench_sensitivity_predictions.csv':'bigcodebench_sensitivity_predictions.csv',
        'sensitivity/candidate_level_augmentation_predictions.csv':'sensitivity_candidate_level_augmentation_predictions.csv',
    }
    if name not in references:
        return False
    a=pd.read_csv(path,low_memory=False)
    b=pd.read_csv(ROOT/'results/reference'/references[name],low_memory=False)
    if name=='rq3/predictions_oof_metadata.csv':
        # The OOF export carries the prediction column, not the manifest indicator.
        b['no_code']=pd.read_csv(ROOT/'data/predictions/oof_predictions.csv',usecols=['no_code']).no_code
    try:
        pd.testing.assert_frame_equal(a,b,check_like=True,check_dtype=False,atol=1e-5,rtol=0)
    except AssertionError:
        return False
    return True

def main():
    import tempfile
    work=tempfile.TemporaryDirectory()
    kernel=Path(work.name)/'cluster.so'
    build=subprocess.run(['g++','-O3','-shared','-fPIC',str(ROOT/'analysis/metrics/cluster.cpp'),'-o',str(kernel)],cwd=ROOT,capture_output=True,text=True)
    check('bootstrap kernel compiles',build.returncode==0,build.stderr[-1000:])
    if build.returncode==0:
        env={**os.environ,'PYTHONPATH':str(ROOT)+os.pathsep+str(ROOT/'src'),'CLUSTER_LIB':str(kernel)}
        tests=subprocess.run([sys.executable,str(ROOT/'tests/test_invariants.py')],cwd=ROOT,env=env,capture_output=True,text=True)
        check('synthetic metric and edge-case tests pass',tests.returncode==0,'passed' if tests.returncode==0 else tests.stdout+tests.stderr)
    else:check('synthetic metric and edge-case tests pass',False,'kernel build failed')
    man=pd.read_csv(ROOT/'data/candidates/candidate_manifest.csv')
    keys=['benchmark','model','task_id','sol_idx']
    check('candidate count is 6843',len(man)==6843,len(man))
    check('candidate keys unique',not man.duplicated(keys).any(),man.duplicated(keys).sum())
    check('task count is 2281',man.task_id.nunique()==2281,man.task_id.nunique())
    check('three generators',man.model.nunique()==3,sorted(man.model.unique()))
    check('four benchmarks',man.benchmark.nunique()==4,sorted(man.benchmark.unique()))
    for unit in ['oof','fixed','external']:
        p=pd.read_csv(ROOT/f'data/predictions/{unit}_predictions.csv')
        pop=man[man.outer.ge(0)] if unit=='oof' else man[man.split.eq('test')] if unit=='fixed' else man[man.benchmark.eq('LiveCodeBench')]
        check(f'{unit} candidate coverage',len(p)==len(pop) and set(map(tuple,p[keys].to_numpy()))==set(map(tuple,pop[keys].to_numpy())),f'pred={len(p)} pop={len(pop)}')
        check(f'{unit} keys unique',not p.duplicated(keys).any())
    for name in ['predictions_oof_all.csv','predictions_fixed.csv','predictions_external.csv']:
        d=pd.read_csv(ROOT/'data/augmentation'/name)
        check(f'RQ3 candidate keys unique: {name}',not d.duplicated(keys).any())
    oofpred=pd.read_csv(ROOT/'data/predictions/oof_predictions.csv',nrows=1)
    judge_cols=[c for c in oofpred if c.startswith(('codejudge_','icescore_','vanilla_'))]
    check('all 27 LLM judge configurations are packaged',len(judge_cols)==27,len(judge_cols))
    for unit,expected in [('fixed',50),('external',42)]:
        l=ROOT/'results/generated/rq3/fit_lineage.csv'
        if l.exists():
            z=pd.read_csv(l);count=int(((z.unit==unit)&z.method.str.startswith('M3+')).sum())
            check(f'{unit} archived augmentation inventory',count==expected,count)
    # Verify training/evaluation disjointness recorded and recomputed by scripts.
    for fname in ['results/generated/rq1/prior_fit_checks.csv','results/generated/rq1/logistic_fit_checks.csv','results/generated/rq3/fit_lineage.csv','results/generated/sensitivity/augmentation_fit_lineage.csv']:
        p=ROOT/fname
        if not p.exists():check(f'reproduction output exists: {fname}',False,'run reproduce.py first');continue
        d=pd.read_csv(p)
        if 'task_disjoint' in d:check(f'task-disjoint lineage: {fname}',d.task_disjoint.astype(str).str.lower().isin(['true','1']).all())
        elif 'task_disjoint' not in d and fname.endswith('fit_lineage.csv'):check(f'task-disjoint lineage field exists: {fname}',False)
    # Compare RQ1 full OOF point values with the frozen corrected primary table.
    out=ROOT/'results/generated/rq1/performance.csv'; exp=ROOT/'results/reference/primary_corrected_points.csv'
    if out.exists() and exp.exists():
        a=pd.read_csv(out);b=pd.read_csv(exp)
        a=a[(a.unit=='oof')&(a.cohort=='full')&(a.aggregation=='equal-benchmark')&(a.benchmark=='MACRO')]
        b=b[(b.unit=='oof')&(b.cohort=='full')&(b.benchmark=='macro')]
        pairs=a.merge(b,on='method',suffixes=('_new','_ref'))
        for x,y in [('auroc','auc'),('pair_accuracy','pair'),('top1','top1')]:
            newcol=f'{x}_new' if f'{x}_new' in pairs else x
            refcol=f'{y}_ref' if f'{y}_ref' in pairs else y
            if newcol in pairs and refcol in pairs:check(f'RQ1 OOF headline points reproduce: {x}',np.allclose(pairs[newcol],pairs[refcol],atol=1e-10,equal_nan=True),float(np.nanmax(np.abs(pairs[newcol]-pairs[refcol]))))
        check('RQ1 all expected method rows found',len(pairs)>=min(25,len(b)),f'matched {len(pairs)} methods of {len(b)}')
    else:check('RQ1 generated and reference results exist',False)
    # Compare every RQ1 point estimate, not just the headline table. The
    # archived macro label maps to the package's equal-benchmark `MACRO` row.
    all_points=ROOT/'results/generated/rq1/performance.csv'; all_ref=ROOT/'results/reference/primary_corrected_points.csv'
    if all_points.exists() and all_ref.exists():
        a=pd.read_csv(all_points); b=pd.read_csv(all_ref)
        a=a[a.aggregation.isin(['benchmark','equal-benchmark'])].copy()
        a.loc[a.aggregation.eq('equal-benchmark'),'benchmark']='macro'
        a=a.rename(columns={'auroc':'auc','pair_accuracy':'pair','candidates':'n'})
        a=a.melt(id_vars=['unit','cohort','benchmark','method','n','tasks'],value_vars=['auc','pair','top1'],var_name='metric',value_name='estimate')
        b=b.melt(id_vars=['unit','benchmark','cohort','method','n','tasks','pair_tasks','top_tasks'],value_vars=['auc','pair','top1'],var_name='metric',value_name='reference')
        m=a.merge(b,on=['unit','cohort','benchmark','method','metric'],suffixes=('_new','_ref'))
        check('all RQ1 point rows and candidate/task counts align',len(m)==len(a)==len(b) and np.array_equal(m.n_new,m.n_ref) and np.array_equal(m.tasks_new,m.tasks_ref),f'{len(a)} regenerated / {len(b)} reference rows; {len(m)} keyed matches')
        check('all RQ1 point estimates reproduce',len(m)==len(a)==len(b) and np.allclose(m.estimate,m.reference,atol=1e-10,equal_nan=True),float(np.nanmax(np.abs(m.estimate-m.reference))) if len(m) else 'no matched rows')
    else:check('all RQ1 point result/reference files exist',False)
    # Paired macro task-bootstrap contrasts are checked in full, including
    # every comparator, method, metric, and interval endpoint.
    pairfile=ROOT/'results/generated/rq1/paired_intervals.csv'; pairref=ROOT/'results/reference/primary_corrected_paired_intervals.csv'
    if pairfile.exists() and pairref.exists():
        a=pd.read_csv(pairfile); b=pd.read_csv(pairref)
        a=a[a.benchmark.eq('MACRO')].copy(); a.benchmark='macro'; a.metric=a.metric.replace({'auroc':'auc'})
        m=a.merge(b,left_on=['unit','benchmark','cohort','baseline','method','metric'],right_on=['unit','benchmark','cohort','reference','method','metric'],suffixes=('_new','_ref'))
        check('all RQ1 paired macro contrasts align',len(m)==len(a)==len(b),f'{len(a)} regenerated / {len(b)} reference rows; {len(m)} keyed matches')
        for x,y in [('effect','estimate'),('lo_new','lo_ref'),('hi_new','hi_ref')]:
            check(f'all RQ1 paired {x} values reproduce',len(m)==len(a)==len(b) and np.allclose(m[x],m[y],atol=1e-10,equal_nan=True),float(np.nanmax(np.abs(m[x]-m[y]))) if len(m) else 'no matched rows')
        if 'valid_bootstrap_replicates' in m:
            check('all RQ1 paired valid-draw counts reproduce',len(m)==len(a)==len(b) and np.array_equal(m.valid_bootstrap_replicates,m.draws),f'{len(m)} paired rows')
    else:check('all RQ1 paired result/reference files exist',False)
    # Main equal-benchmark intervals and pooled/task-weighted sensitivities.
    new_abs=ROOT/'results/generated/rq1/absolute_intervals.csv';old_abs=ROOT/'results/reference/primary_corrected_absolute_intervals.csv'
    if new_abs.exists() and old_abs.exists():
        a=pd.read_csv(new_abs);b=pd.read_csv(old_abs)
        a=a[(a.unit=='oof')&(a.cohort=='full')&(a.aggregation=='equal-benchmark')]
        b=b[(b.unit=='oof')&(b.cohort=='full')&(b.benchmark=='macro')]
        m=a.merge(b,on='method',suffixes=('_new','_ref'))
        for metric,source_metric in [('auroc','auc'),('pair_accuracy','pair'),('top1','top1')]:
            x=m[m.metric_new.eq(metric)&m.metric_ref.eq(source_metric)]
            if len(x):check(f'RQ1 absolute CI: {metric}',np.allclose(x.lo_new,x.lo_ref,atol=1e-10,equal_nan=True) and np.allclose(x.hi_new,x.hi_ref,atol=1e-10,equal_nan=True),f'{len(x)} methods')
    else:check('RQ1 absolute intervals and reference exist',False)
    new_pool=ROOT/'results/generated/rq1/performance.csv';old_pool=ROOT/'results/reference/rq1_pooled_taskweighted_performance.csv'
    if new_pool.exists() and old_pool.exists():
        a=pd.read_csv(new_pool);b=pd.read_csv(old_pool)
        a=a[(a.unit=='oof')&(a.cohort=='full')&(a.aggregation=='pooled/task-weighted')]
        b=b[b.unit.eq('oof')]
        m=a.merge(b,on='method',suffixes=('_new','_ref'))
        checks=[]
        for metric,oldmetric in [('auroc','auc'),('pair_accuracy','pair'),('top1','top1')]:
            x=m[m.metric.eq(oldmetric)&m.method.ne('no_code')]
            checks.append(len(x)>0 and np.allclose(x[metric],x.estimate,atol=1e-9,equal_nan=True))
        check('RQ1 pooled/task-weighted sensitivity points reproduce (excluding orientation-different no_code flag)',bool(checks) and all(checks),f'{len(m)} matched method-metric rows; no_code orientation checked separately')
        pred=pd.read_csv(ROOT/'data/predictions/oof_predictions.csv')
        base=man[man.outer.ge(0)].merge(pred,on=keys,validate='one_to_one',suffixes=('_manifest','_score'))
        ref=reference_points(base.label_full,1-pd.to_numeric(base.no_code_score,errors='coerce'),base.task_id)
        old=b[b.method.eq('no_code')].set_index('metric')
        order=['auc','pair','top1']; observed=np.array([old.loc[k,'estimate'] for k in order])
        check('archived pooled no_code reference is the inverted correctness-score orientation',np.allclose(ref,observed,atol=1e-9,equal_nan=True),f'inverted-score reference={ref.tolist()}; archived={observed.tolist()}')
    else:check('RQ1 pooled/task-weighted reference exists',False)
    # Verify corrected M3 fitted probabilities and their full-population metrics.
    p=ROOT/'results/generated/rq3/predictions_fixed.csv';e=ROOT/'results/reference/primary_rq3_predictions_fixed.csv'
    if p.exists() and e.exists():
        a=pd.read_csv(p);b=pd.read_csv(e)
        for c in ['M3','M3+orig_s42','M3+orig_s43','M3+orig_s44']:
            if c in a and c in b:check(f'fixed held-out probabilities reproduce: {c}',np.allclose(a[c],b[c],atol=1e-8,rtol=0),float(np.max(np.abs(a[c]-b[c]))))
    # Reproduce every RQ3 paired effect and adjusted comparison, not only the
    # headline ICT rows.
    a_path=ROOT/'results/generated/rq3/paired_task_bootstrap_contrasts.csv'
    b_path=ROOT/'results/reference/primary_rq3_paired_task_bootstrap_contrasts.csv'
    if a_path.exists() and b_path.exists():
        a=pd.read_csv(a_path);b=pd.read_csv(b_path)
        keys=['unit','cohort','benchmark','base','method','metric']
        m=a.merge(b,on=keys,suffixes=('_new','_ref'))
        check('all RQ3 paired contrast rows align',len(m)==len(a)==len(b),f'{len(a)} / {len(b)} rows')
        for c in ['estimate','lo','hi','p_boot','p_adjusted']:
            if c+'_new' in m:check(f'all RQ3 paired {c} values reproduce',np.allclose(m[c+'_new'],m[c+'_ref'],atol=1e-10,equal_nan=True),float(np.nanmax(np.abs(m[c+'_new']-m[c+'_ref']))))
    else:check('RQ3 paired results and reference exist',False)
    # Compare all per-benchmark/cohort performance rows.
    a_path=ROOT/'results/generated/rq3/performance_by_benchmark_and_cohort.csv'
    b_path=ROOT/'results/reference/paper_rq3_all_performance.csv'
    if a_path.exists() and b_path.exists():
        a=pd.read_csv(a_path);b=pd.read_csv(b_path)
        keys=['unit','cohort','benchmark','method'];m=a.merge(b,on=keys,suffixes=('_new','_ref'))
        check('all RQ3 performance rows align',len(m)==len(a)==len(b),f'{len(a)} / {len(b)} rows')
        for c in ['auc','macro_pair','top1','somers_d','brier','log_loss']:
            if c+'_new' in m:
                tol=1e-5 if c in {'brier','log_loss'} else 1e-9
                check(f'all RQ3 {c} values reproduce (atol={tol:g})',np.allclose(m[c+'_new'],m[c+'_ref'],atol=tol,equal_nan=True),float(np.nanmax(np.abs(m[c+'_new']-m[c+'_ref']))))
    else:check('RQ3 performance and reference exist',False)
    # Crash-independent predictor feature lists and population coverage.
    sens=ROOT/'results/generated/sensitivity/candidate_level_augmentation_predictions.csv'
    if sens.exists():
        d=pd.read_csv(sens)
        check('crash-independent held-out output contains no crash feature',not any(c.lower() in {'crash','crashed'} for c in d.columns),','.join(d.columns))
        check('crash-independent scores finite',np.isfinite(d[['M2','M3','M2_plus_score','M3_plus_score']].to_numpy(float)).all())
        check('no duplicate candidate-method rows',not d.duplicated(['unit','method','benchmark','model','task_id','sol_idx']).any())
    else:check('crash-independent analysis generated',False)
    # The existing independent reference implementation reported 208 checks;
    # keep that report immutable and require its local replay to retain that count.
    hist=json.loads((ROOT/'results/reference/legacy_208_checks.json').read_text())
    check('archived independent verification reports 208 passed checks',hist.get('status')=='PASS' and hist.get('number_of_checks')==208 and sum(bool(x.get('passed')) for x in hist['checks'])==208,hist.get('number_of_checks'))
    local=ROOT/'results/generated/sensitivity/independent_verification.json'
    if local.exists():
        v=json.loads(local.read_text());check('local independent verification passes',v.get('status')=='PASS',v.get('status'))
        check('local independent verification count',v.get('number_of_checks')==208,v.get('number_of_checks'))
    else:check('local independent verification generated',False)
    bcb=ROOT/'results/generated/sensitivity/bigcodebench/bigcodebench_label_sensitivity_points.csv'
    bcbref=ROOT/'results/reference/bigcodebench_label_sensitivity_points.csv'
    if bcb.exists() and bcbref.exists():
        a=pd.read_csv(bcb);b=pd.read_csv(bcbref)
        check('BigCodeBench disputed-record sensitivity rows match',len(a)==len(b) and set(a.columns)==set(b.columns),f'{len(a)} vs {len(b)}')
        if set(a.columns)==set(b.columns) and {'population','scenario','method','metric','estimate'}<=set(a.columns):
            m=a.merge(b,on=['population','scenario','method','metric','seed'],suffixes=('_new','_ref'))
            check('BigCodeBench sensitivity point estimates',len(m)==len(a) and np.allclose(m.estimate_new,m.estimate_ref,atol=1e-8,equal_nan=True),f'max abs error={float(np.nanmax(np.abs(m.estimate_new-m.estimate_ref))):.3g}' if len(m) else 'no rows')
    else:check('BigCodeBench label sensitivity regenerated',False)
    bcbv=ROOT/'results/generated/sensitivity/bigcodebench/bigcodebench_sensitivity_independent_verification.json'
    if bcbv.exists():
        v=json.loads(bcbv.read_text());check('BigCodeBench independent checks pass',v.get('status')=='PASS',v.get('status'))
    else:check('BigCodeBench independent verification generated',False)
    check_manuscript()
    tests=subprocess.run([sys.executable,'-B',str(ROOT/'analysis/verification/publication.py')],
                         cwd=ROOT,capture_output=True,text=True)
    check('Independent publication checks',tests.returncode==0,'passed' if tests.returncode==0 else tests.stdout+tests.stderr)
    # The release manifest includes this report, which is written below.
    bad=[]
    regenerated=[]
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        if not line.strip():continue
        digest,rel=line.split('  ',1)
        if rel=='results/generated/verification_report.json':continue
        f=ROOT/rel
        if not f.is_file():
            bad.append(rel)
            continue
        data=f.read_bytes()
        if hashlib.sha256(data).hexdigest()==digest:continue
        if rel.startswith('results/generated/') and (
                (f.suffix=='.json' and hashlib.sha256(data+b'\n').hexdigest()==digest)
                or portable_output(f)):
            regenerated.append(rel)
        else:
            bad.append(rel)
    check('SHA256 and regenerated output checks',not bad,bad)
    result={'status':'PASS' if not failed else 'FAIL','regenerated_with_different_bytes':regenerated,'checks_passed':len(passed),'checks_failed':len(failed),'passed':passed,'failed':failed}
    (ROOT/'results/generated/verification_report.json').parent.mkdir(parents=True,exist_ok=True)
    (ROOT/'results/generated/verification_report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'status':result['status'],'checks_passed':len(passed),'checks_failed':len(failed),'failures':failed},indent=2))
    raise SystemExit(1 if failed else 0)
if __name__=='__main__':main()
