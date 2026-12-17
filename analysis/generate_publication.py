"""Generate tables and vector figures from regenerated numerical result CSVs."""
from pathlib import Path
import pandas as pd
from scipy.stats import false_discovery_control
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.frozen import manuscript_family, manuscript_scores
OUT=ROOT/'results/generated';T=OUT/'supplement/tables';F=OUT/'supplement/figures';T.mkdir(parents=True,exist_ok=True);F.mkdir(parents=True,exist_ok=True)
from manuscript import display
def latex(s):return display(str(s)).replace('_',r'\_').replace('&',r'\&')
def table(path,caption,label,header,rows):
    lines=[r'\begin{table*}[t]',r'\centering',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{tabular}{'+('l'+'r'*(len(header)-1))+'}',r'\hline',' & '.join(header)+r' \\',r'\hline']
    lines += [r' & '.join(row)+r' \\' for row in rows]
    lines += [r'\hline',r'\end{tabular}',r'\end{table*}']
    path.write_text('\n'.join(lines)+'\n')
def main():
    (OUT/'tables').mkdir(exist_ok=True)
    p=pd.read_csv(OUT/'rq1/performance.csv')
    z=p[(p.unit=='oof')&(p.cohort=='full')&(p.aggregation=='equal-benchmark')]
    choose=['prior_global','prior_benchmark','prior_model','prior_benchmark_model','crash','prior_model_nc','lr_identity','lr_status','orig_mean','lever_s42','openia_s42','rankef_s42','diting_1p5b','diting_7b']
    # The comprehensive machine-readable table contains every compatible method.
    z=z[~z.method.str.contains('codescore')]
    z.to_csv(T/'rq1_all_methods.csv',index=False)
    wide=z.set_index('method')[['auroc','pair_accuracy','top1']].sort_index()
    lines=[r'\begin{longtable}{lrrr}',r'\caption{All compatible OOF evaluator configurations, full population, equal-benchmark macro.}\label{tab:rq1-all-rep}\\',r'\hline Method & AUROC & Pairwise accuracy & Top-1 \\',r'\hline']
    for method,row in wide.iterrows():lines.append(f"{latex(method)} & {row.auroc:.4f} & {row.pair_accuracy:.4f} & {row.top1:.4f}"+r" \\")
    lines += [r'\hline',r'\end{longtable}'];(T/'rq1_all_methods.tex').write_text('\n'.join(lines)+'\n')
    rows=[]
    for m in choose:
        q=z[z.method.eq(m)]
        if q.empty:continue
        v=q.iloc[0];rows.append([latex(m),f"{v.auroc:.3f}",f"{v.pair_accuracy:.3f}",f"{v.top1:.3f}"])
    table(T/'rq1_oof_principal.tex','OOF full-population point estimates, equal-benchmark aggregation. Method inputs differ; this is a practical-strategy comparison.', 'tab:rep-rq1', ['Method','AUROC','Pairwise accuracy','Top-1'],rows)
    bench=p[(p.unit=='oof')&(p.cohort=='full')&(p.aggregation=='benchmark')&p.method.isin(['prior_model','prior_model_nc','lr_status','crash','orig_mean','openia_s42','rankef_s42','diting_7b'])]
    brows=[]
    for (b,m),v in bench.set_index(['benchmark','method']).iterrows():brows.append([latex(b),latex(m),f'{v.auroc:.3f}',f'{v.pair_accuracy:.3f}',f'{v.top1:.3f}',str(int(v.candidates)),str(int(v.tasks))])
    table(T/'rq1_benchmark_specific.tex','Benchmark-specific OOF full-population estimates. Each benchmark is shown separately; intervals are available in the machine-readable results.', 'tab:rep-rq1-benchmark',['Benchmark','Method','AUROC','Pair','Top-1','Candidates','Tasks'],brows)
    # paired uncertainty from regenerated primary results
    ci=pd.read_csv(OUT/'rq1/paired_intervals.csv')
    q=ci[(ci.unit=='oof')&(ci.cohort=='full')&(ci.benchmark=='MACRO')&(ci.baseline=='lr_status')]
    rows=[]
    for m in choose:
        for metric in ['auroc','pair','top1']:
            r=q[(q.method.eq(m))&(q.metric.eq(metric))]
            if r.empty:continue
            r=r.iloc[0]; est=r['effect']
            lo=r['lo'];hi=r['hi']
            rows.append([latex(m),metric,f'{est:.3f}',f'[{lo:.3f}, {hi:.3f}]'])
    table(T/'rq1_paired_vs_status.tex','Paired OOF effect relative to Logistic M3. Whole tasks are resampled within benchmark; confidence intervals are descriptive.', 'tab:rep-rq1-paired',['Method','Metric','Difference',r'95\% CI'],rows)
    # AUROC/pair scatter, including all compatible frozen evaluators.
    fig,ax=plt.subplots(figsize=(7.4,4.7))
    learned=z[~z.method.isin(['prior_global','prior_benchmark','prior_model','prior_benchmark_model','crash','no_code','prior_model_nc','lr_identity','lr_status','lr_refitNC'])]
    ax.scatter(learned.auroc,learned.pair_accuracy,s=25,alpha=.7,label='Learned evaluators and judges',color='#2673a6')
    cheap=z[z.method.isin(['prior_model','prior_model_nc','lr_identity','lr_status','crash'])]
    ax.scatter(cheap.auroc,cheap.pair_accuracy,s=42,marker='D',label='Inexpensive baselines',color='#d97920')
    ax.set(xlabel='Candidate-level AUROC',ylabel='Pairwise accuracy',xlim=(.4,1.01),ylim=(.4,1.01));ax.grid(alpha=.2);ax.legend(frameon=False);fig.tight_layout();fig.savefig(F/'rq1_auc_vs_pair.pdf',bbox_inches='tight',metadata={'CreationDate':None});plt.close(fig)
    r=pd.read_csv(OUT/'rq3/paired_task_bootstrap_contrasts.csv',float_precision='round_trip')
    # Keep the archived, unfiltered adjustments in the bootstrap output.
    # Recompute exploratory families before selecting single-score effects.
    macro=r[(r.cohort=='full') & (r.benchmark=='macro') & (r.base=='M3')]
    family=manuscript_family(macro).copy()
    exploratory=family.adjustment_family.str.startswith('exploratory BH') & family.p_boot.notna()
    for _, group in family[exploratory].groupby(['unit','metric']):
        family.loc[group.index,'p_adjusted']=false_discovery_control(group.p_boot, method='bh')
    q=manuscript_scores(family)
    q.to_csv(OUT/'tables/rq3_all_paired_effects.csv',index=False)
    subset=q[q.method.str.contains('orig_s4|seed_average',regex=True)].copy()
    if len(subset):
        subset['score']=subset.method;subset['effect']=subset.estimate
        fig,axs=plt.subplots(1,3,figsize=(10,4),sharey=True)
        for ax,metric in zip(axs,['auc','macro_pair','top1']):
            g=subset[subset.metric.eq(metric)].reset_index(drop=True); y=range(len(g));ax.axvline(0,color='.4',lw=.7)
            ax.errorbar(g.estimate,y,xerr=[g.estimate-g.lo,g.hi-g.estimate],fmt='o',ms=3,capsize=2,color='#315f8c')
            ax.set_title(metric);ax.set_yticks(list(y),g.method.map(display),fontsize=5);ax.grid(axis='x',alpha=.2)
        fig.tight_layout();fig.savefig(F/'rq3_ict_increment.pdf',bbox_inches='tight',metadata={'CreationDate':None});plt.close(fig)
    # Full configuration direction counts and all-config incremental forest plots.
    direction=[]
    for unit,g in q.groupby('unit'):
        for metric,label in [('auc','AUROC'),('macro_pair','Pairwise accuracy'),('top1','Top-1 accuracy')]:
            a=g[g.metric.eq(metric)]
            positive=a.estimate.gt(1e-12)
            negative=a.estimate.lt(-1e-12)
            significant=a.p_adjusted.lt(.05)
            direction.append(dict(unit=unit,metric=label,configurations=len(a),
                                  positive=positive.sum(),negative=negative.sum(),
                                  zero=a.estimate.abs().le(1e-12).sum(),
                                  holm_or_bh_significant=significant.sum(),
                                  significant_positive=(positive & significant).sum(),
                                  significant_negative=(negative & significant).sum()))
    pd.DataFrame(direction).to_csv(OUT/'tables/rq3_direction_counts.csv',index=False)
    drows=[[r.unit,r.metric,str(r.configurations),str(r.positive),str(r.negative),str(r.zero),str(r.significant_positive),str(r.significant_negative)] for r in pd.DataFrame(direction).itertuples()]
    table(OUT/'tables/rq3_direction_counts.tex','Direction counts across compatible fitted score augmentations; configurations are related methods, not independent replications.', 'tab:rep-rq3-direction',['Population','Metric','Configurations','Positive','Negative','Zero','Significant gains','Significant losses'],drows)
    bcb=OUT/'sensitivity/bigcodebench/bigcodebench_label_sensitivity_points.csv'
    if bcb.exists():
        pd.read_csv(bcb).to_csv(T/'bigcodebench_label_sensitivity.csv',index=False)
    for unit in ['fixed','external']:
        for metric,label in [('auc','AUROC'),('macro_pair','Pairwise accuracy'),('top1','Top-1')]:
            g=q[(q.unit==unit)&(q.metric==metric)].sort_values('estimate').reset_index(drop=True)
            if g.empty:continue
            fig,ax=plt.subplots(figsize=(7.3,max(3.2,.18*len(g))))
            yy=range(len(g));ax.axvline(0,color='.4',lw=.7)
            ax.errorbar(g.estimate,yy,xerr=[g.estimate-g.lo,g.hi-g.estimate],fmt='o',ms=2.7,capsize=1.8,color='#315f8c')
            ax.set_yticks(list(yy),g.method.map(display),fontsize=5);ax.set_xlabel('Change versus Logistic M3');ax.set_title(f'{unit.title()} incremental {label.lower()}');ax.grid(axis='x',alpha=.2);fig.tight_layout()
            fig.savefig(F/f'rq3_{unit}_{metric}_forest.pdf',bbox_inches='tight',metadata={'CreationDate':None});plt.close(fig)
    # Reliability diagrams use only probabilities from held-out fitted models.
    rel=pd.read_csv(OUT/'rq3/reliability_bins.csv')
    # Suppress platform-dependent solver noise in PDF coordinates only.
    rel['mean_pred']=rel.mean_pred.round(6)
    for unit in ['fixed','external']:
        g=rel[(rel.unit==unit)&(rel.cohort=='full')&rel.method.isin(['M3','M3+orig_s42','M3+orig_s43','M3+orig_s44','M5_seed_average'])]
        if g.empty:continue
        fig,ax=plt.subplots(figsize=(4.4,4.0));ax.plot([0,1],[0,1],ls='--',lw=.8,color='.5')
        for method,z in g.groupby('method'):
            ax.plot(z.mean_pred,z.observed,marker='o',ms=3,label=display(method))
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed correctness',title=f'{unit.title()} calibration');ax.legend(frameon=False,fontsize=6);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(F/f'rq3_calibration_{unit}.pdf',bbox_inches='tight',metadata={'CreationDate':None});plt.close(fig)
    sens=pd.read_csv(OUT/'sensitivity/m2_augmentation_effects.csv')
    sens=sens[~sens.score.str.contains('codescore|seed_',na=False)]
    sens.to_csv(T/'crash_independent_effects.csv',index=False)
    full=sens[(sens.aggregation=='equal-benchmark')&(sens.benchmark=='MACRO')]
    signrows=[]
    for (unit,baseline,metric),g in full.groupby(['unit','baseline','metric']):
        signrows.append(dict(unit=unit,baseline=baseline,metric=metric,configurations=len(g),positive=int((g.effect>1e-12).sum()),negative=int((g.effect< -1e-12).sum()),zero=int((g.effect.abs()<=1e-12).sum()),ci_positive=int((g.lo>0).sum()),ci_negative=int((g.hi<0).sum())))
    pd.DataFrame(signrows).to_csv(T/'crash_independent_direction_counts.csv',index=False)
    r1summary=pd.read_csv(OUT/'rq1/performance.csv')
    bsum=r1summary[(r1summary.cohort=='full')&(r1summary.aggregation=='equal-benchmark')&r1summary.method.isin(['prior_model','prior_model_nc','crash','lr_identity','lr_status','orig_mean'])]
    bsum.to_csv(T/'rq1_baseline_summary.csv',index=False)
    dd=pd.read_csv(OUT/'sensitivity/m2_m3_increment_difference.csv')
    dd=dd[~dd.score.str.contains('codescore|seed_',na=False)]
    for unit in ['fixed','external']:
        for metric in ['auroc','top1_accuracy']:
            g=dd[(dd.unit==unit)&(dd.aggregation=='equal-benchmark')&(dd.metric==metric)].sort_values('effect').reset_index(drop=True)
            if g.empty:continue
            fig,ax=plt.subplots(figsize=(7.3,max(3.2,.18*len(g))));yy=range(len(g));ax.axvline(0,color='.4',lw=.7)
            ax.errorbar(g.effect,yy,xerr=[g.effect-g.lo,g.hi-g.effect],fmt='o',ms=2.6,capsize=1.5,color='#287a62')
            ax.set_yticks(list(yy),g.score.map(display),fontsize=4.5);ax.set_xlabel('(M2+score − M2) − (M3+score − M3)');ax.set_title(f'{unit.title()} status-free versus status-aware incremental {metric}');ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(F/f'sensitivity_{unit}_{metric}_increment_difference.pdf',bbox_inches='tight',metadata={'CreationDate':None});plt.close(fig)
    print('Publication tables and vector figures regenerated from results/generated.')
if __name__=='__main__':main()
