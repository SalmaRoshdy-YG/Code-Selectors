"""Regenerate metric-agreement and within-generator results from frozen rows."""
from pathlib import Path
import sys
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.frozen import manuscript_scores
KEY=['benchmark','model','task_id','sol_idx']

def main():
    o=ROOT/'results/generated/rq2';o.mkdir(parents=True,exist_ok=True)
    r1=pd.read_csv(o.parent/'rq1/performance.csv',float_precision='round_trip')
    r1=r1.query("cohort=='full' and aggregation=='equal-benchmark'")
    learned=['orig_mean','lever_s42','openia_s42','rankef_s42','diting_1p5b','diting_7b']
    judges=[f'{p}_{g}{c}' for p in ('codejudge','icescore','vanilla')
            for g in ('DeepSeek','Llama','Qwen') for c in ('','_inputs','_trace')]
    standalone=[]
    panels=[]
    for unit,z in r1.groupby('unit'):
        wide=z.set_index('method',verify_integrity=True)
        panels.append(wide.loc[learned+judges].reset_index())
        for group,names in [('judges',judges),('six_standalone_families',learned),
                            ('combined',learned+judges)]:
            for a,b in combinations(['auroc','pair_accuracy','top1'],2):
                v=wide.loc[names,[a,b]]
                assert v.notna().all().all()
                standalone.append(dict(unit=unit,configuration_group=group,metric_a=a,metric_b=b,
                    n_configurations=len(v),spearman=spearmanr(v[a],v[b]).statistic,
                    kendall=kendalltau(v[a],v[b]).statistic))
    pd.concat(panels).to_csv(o/'standalone_methods.csv',index=False)
    groups=pd.DataFrame(standalone)
    groups.to_csv(o/'metric_agreement.csv',index=False)
    primary=groups.query("configuration_group=='combined'").drop(columns='configuration_group')
    primary.to_csv(o/'standalone_metric_agreement.csv',index=False)
    within=[]; somers=[]; metric_rows=[]
    man=pd.read_csv(ROOT/'data/candidates/candidate_manifest.csv')
    for unit,file in [('oof','oof_predictions.csv'),('fixed','fixed_predictions.csv'),('external','external_predictions.csv')]:
        if unit=='oof':pop=man[man.outer.ge(0)]
        elif unit=='fixed':pop=man[man.split.eq('test')]
        else:pop=man[man.benchmark.eq('LiveCodeBench')]
        p=pd.read_csv(ROOT/'data/predictions'/file);d=pop.merge(p,on=KEY,validate='one_to_one')
        assert len(d)==len(p)==len(pop)
        # Retain prediction values for fields also present in the manifest.
        for c in p.columns.intersection(pop.columns).difference(KEY):
            d[c]=d[c+'_y']
        methods=[c for c in p.columns if c not in KEY]
        # Full-population task metrics and Somers' D for every compatible score.
        from analysis.metrics.cluster import cluster
        _,pid=np.unique((d.benchmark.astype(str)+'::'+d.task_id.astype(str)).to_numpy(),return_inverse=True)
        for m in methods:
            s=pd.to_numeric(d[m],errors='coerce').to_numpy(float);y=d.label_full.to_numpy(int)
            auc=float(roc_auc_score(y,s)) if np.unique(y).size==2 else np.nan
            pm=cluster(y.astype(float),s,pid.astype(np.int32),np.ones((1,len(np.unique(pid))),np.int32))[0][0]
            task=d.assign(_s=s).groupby(['benchmark','task_id'],sort=False).agg(y=('label_full','mean'),s=('_s','mean'))
            yt=task.y.to_numpy();st=task.s.to_numpy()
            tau=kendalltau(st,yt).statistic if len(task)>1 else np.nan
            ux=len(task)**2-int(task.s.value_counts().to_numpy()@task.s.value_counts().to_numpy())
            uy=len(task)**2-int(task.y.value_counts().to_numpy()@task.y.value_counts().to_numpy())
            som=float(tau*np.sqrt(ux/uy)) if uy and np.isfinite(tau) else np.nan
            metric_rows.append(dict(unit=unit,method=m,auroc=auc,pair_accuracy=pm[1],top1=pm[2],somers_d=som,candidates=len(d),tasks=d.task_id.nunique()))
            somers.append(dict(unit=unit,method=m,somers_d=som,candidates=len(d),tasks=len(task)))
        groups=['benchmark','model']+(['outer'] if unit=='oof' else [])
        for vals,g in d.groupby(groups,sort=True):
            if not isinstance(vals,tuple):vals=(vals,)
            rec=dict(unit=unit,benchmark=vals[0],generator=vals[1],fold=vals[2] if unit=='oof' else 'all',n=len(g),correct=int(g.label_full.sum()))
            y=g.label_full.to_numpy(int)
            for m in methods:
                s=pd.to_numeric(g[m],errors='coerce').to_numpy(float)
                rec[m]=float(roc_auc_score(y,s)) if len(np.unique(y))==2 else np.nan
                if len(np.unique(y))==2 and np.ptp(s)==0 and not np.isclose(rec[m],.5):raise AssertionError('Constant-score AUROC must be 0.5')
            within.append(rec)
    pd.DataFrame(within).to_csv(o/'within_generator_auc_cells.csv',index=False)
    metrics=pd.DataFrame(metric_rows);metrics.to_csv(o/'all_method_metrics.csv',index=False)
    pd.DataFrame(somers).to_csv(o/'problem_level_somers_d.csv',index=False)
    # The paper ranks fitted augmentations by equal-benchmark macro scores.
    # Round-trip parsing preserves ties at the precision of the saved estimates.
    performance=pd.read_csv(o.parent/'rq3/performance_by_benchmark_and_cohort.csv',
                            float_precision='round_trip')
    fitted=manuscript_scores(performance[performance.benchmark.eq('macro')])
    columns=['somers_d','auc','macro_pair','top1','auprc_incorrect']
    labels={'auc':'auroc','macro_pair':'pair_accuracy'}
    rankcorr=[]
    for (unit,cohort),g in fitted.groupby(['unit','cohort']):
        if g.method.duplicated().any():
            raise ValueError(f'Duplicate fitted scores in {unit} {cohort}')
        for a,b in combinations(columns,2):
            z=g[[a,b]].dropna()
            rankcorr.append(dict(unit=unit,cohort=cohort,metric_a=labels.get(a,a),
                                 metric_b=labels.get(b,b),n_configurations=len(z),
                                 spearman=spearmanr(z[a],z[b]).statistic,
                                 kendall=kendalltau(z[a],z[b]).statistic,
                                 interpretation='descriptive rank correlation across fitted configurations'))
    ranks=pd.DataFrame(rankcorr)
    ranks.to_csv(o/'metric_rank_correlations.csv',index=False)
    full=ranks.query("cohort=='full'").copy()
    assert full.groupby('unit').n_configurations.unique().map(list).to_dict()=={
        'fixed':[47],'external':[42]}
    full.to_csv(o/'augmented_metric_agreement.csv',index=False)
    print(f'RQ2 regenerated for {len(within)} cells and {len(primary)} standalone comparisons')


if __name__=='__main__':
    main()
