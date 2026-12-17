"""Manuscript figures and numerical tables from the regenerated estimates."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'results/generated'
T = OUT / 'tables'
F = OUT / 'figures'
S = OUT / 'sensitivity/ranking'
LABELS = {'prior_model':'Generator success rate', 'prior_model_nc':'Combined rule',
          'crash':'Crash detector', 'lr_identity':'Logistic M2', 'lr_status':'Logistic M3',
          'orig_mean':'ICT-Eval', 'ICT':'ICT-Eval', 'NoTrace':'No-trace', 'AllTests':'AllExposed',
          'HumanEvalPlus':'HumanEval+', 'MBPP':'MBPP+', 'DeepSeek':'DeepSeek-R1',
          'G':'Logistic G', 'P1':'Pairwise logistic P1', 'P2':'Pairwise logistic P2',
          'M2':'Logistic M2', 'M3':'Logistic M3', 'oof':'OOF', 'fixed':'Fixed test',
          'external':'LiveCodeBench', 'DL':'R1–Llama', 'DQ':'R1–Qwen', 'QL':'Qwen–Llama',
          'trio':'All three', 'auc':'AUROC','macro_pair':'Pairwise accuracy','top1':'Top-1 accuracy',
          'diting_1p5b':'Code-DiTing 1.5B','diting_7b':'Code-DiTing 7B'}
METRICS = ['AUROC','Pairwise accuracy','Top-1 accuracy']


LABELS.update(prior_global='Overall success rate',prior_benchmark='Benchmark success rate',
              prior_benchmark_model='Generator success rate by benchmark',lever_s42='LEVER (verifier)',
              openia_s42='OPENIA',rankef_s42='RankEF')


def display(key):
    if key.startswith(('vanilla_','codejudge_','icescore_')):
        strategy,model,*context=key.split('_')
        label={'vanilla':'Vanilla','codejudge':'CodeJudge','icescore':'ICE-Score'}[strategy]
        return display(model)+' '+label+' ('+('+ '+context[0] if context else 'static')+')'
    if key in LABELS:
        return LABELS[key]
    if '+' in key:
        return ' + '.join(map(display,key.split('+')))
    for prefix,name in [('alltests_', 'AllExposed'), ('notrace_', 'No-trace'),
                        ('orig_', 'ICT-Eval'), ('lever_', 'LEVER'), ('rankef_', 'RankEF'),
                        ('openia_', 'OPENIA'), ('codejudge_', 'CodeJudge'), ('icescore_', 'ICE-Score')]:
        if key.startswith(prefix):
            return name+' '+key[len(prefix):].replace('_',' ')
    return key.replace('_',' ')


def finish(fig,name):
    fig.savefig(F/(name+'.pdf'),metadata={'CreationDate':None,'Creator':None})
    plt.close(fig)


def figures():
    # Page dimensions in inches and panel margins match the paper's vector graphics.
    plt.rcParams.update({'pdf.fonttype':42,'axes.grid':False,'font.size':8,
                         'axes.linewidth':.6,'axes.labelsize':8,'axes.titlepad':4,
                         'xtick.major.size':2,'ytick.major.size':2,
                         'xtick.major.width':.6,'ytick.major.width':.6})
    df = pd.read_csv(OUT/'rq1/benchmark_intervals.csv')
    methods = ['crash','prior_model','prior_model_nc','orig_mean']
    colors = ['#aecde4','#478fc0','#193f62','#e28c36']
    assert set(df.method)==set(methods) and len(df)==48
    fig,axes = plt.subplots(1,4,figsize=(7.05,1.78),sharey=True)
    fig.subplots_adjust(left=.064,right=.996,bottom=.14,top=.757,wspace=.105)
    for i,b in enumerate(['HumanEvalPlus','MBPP','BigCodeBench','LiveCodeBench']):
        ax = axes[i]
        for j,m in enumerate(methods):
            s = df[(df.benchmark==b)&(df.method==m)].set_index('metric').loc[['auroc','pair_accuracy','top1']]
            bars = ax.bar(np.arange(3)+.202*(j-1.5),s.estimate,.188,label=display(m),color=colors[j],
                   yerr=[s.estimate-s.lo,s.hi-s.estimate],capsize=1.15,
                   error_kw={'elinewidth':.6,'capthick':.6,'ecolor':'#131a20'})
            for cap in bars.errorbar.lines[1]:
                cap.set_markerfacecolor('#1f77b4')
        ax.set_xticks(range(3),['AUROC','Pairwise','Top-1'])
        ax.set_yticks(np.arange(5)/4,['0','.25','.50','.75','1'])
        ax.tick_params(axis='x',length=0,pad=3,labelsize=7.3)
        ax.tick_params(axis='y',length=0,pad=3,labelsize=7.1)
        for spine in ax.spines.values():
            spine.set_color('#596571')
            spine.set_linewidth(.55)
        ax.grid(axis='y',color='#d7dde2',alpha=1,lw=.45)
        ax.set_title(f'({chr(97+i)}) {display(b)}',fontsize=8.1)
        ax.set(xlim=(-.49,2.49),ylim=(0,1.045))
    axes[0].set_ylabel('Score',labelpad=2)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='upper center',frameon=False,
               fontsize=7.9,handlelength=1.2,handletextpad=.45,columnspacing=1.6,
               bbox_to_anchor=(.51,1.005))
    finish(fig,'rq1_benchmarks')

    ranks = pd.read_csv(OUT/'rq2/augmented_metric_agreement.csv')
    pairs = [('somers_d','auroc'),('auroc','pair_accuracy'),('auroc','top1'),('pair_accuracy','top1')]
    fig,ax = plt.subplots(figsize=(3.45,1.84))
    fig.subplots_adjust(left=.176,right=.99,bottom=.225,top=.97)
    for i,u in enumerate(['fixed','external']):
        z = ranks[ranks.unit==u].set_index(['metric_a','metric_b']).loc[pairs]
        ax.bar(np.arange(4)+.36*(i-.5),z.spearman,.34,label=['Fixed test','LCB'][i])
    ax.set_axisbelow('line')
    ax.set_xticks(range(4),['AUROC\nvs. D','AUROC\nvs. Pairwise','AUROC\nvs. Top-1','Pairwise\nvs. Top-1'])
    ax.axhline(0,color='black',lw=.55)
    ax.set_ylabel('Spearman ρ',labelpad=4)
    ax.set_ylim(-.36,1.06)
    ax.set_yticks(np.arange(-1,5)/4)
    ax.legend(frameon=False,loc='lower left',ncol=2,fontsize=7.2,handlelength=1.6,
              columnspacing=1)
    finish(fig,'rq2_agreement')

    changes = pd.read_csv(T/'rq3_all_paired_effects.csv')
    fig,axes = plt.subplots(2,3,figsize=(7.05,2.62),sharex=True,sharey=True)
    fig.subplots_adjust(left=.078,right=.995,bottom=.18,top=.915,wspace=.17,hspace=.47)
    bins = np.arange(-20.5,21)/100
    counts=[]
    for i,(unit,count) in enumerate([('fixed',47),('external',42)]):
        for j,m in enumerate(['auc','macro_pair','top1']):
            z = changes[(changes.unit==unit)&(changes.metric==m)]
            assert len(z)==z.method.nunique()==count and z.estimate.notna().all()
            ax = axes[i,j]
            n,_,_ = ax.hist(z.estimate,bins=bins,rwidth=.86)
            assert sum(n)==count
            counts.extend(dict(unit=unit,metric=m,lower=l,upper=h,models=int(v))
                          for l,h,v in zip(bins,bins[1:],n))
            ax.set(xlim=(-.2,.2),ylim=(0,24),yticks=[0,10,20],xticks=[-.1,0,.1])
            ax.axvline(0,ls='--',color='black',lw=.7)
            ax.grid(axis='y',lw=.35,alpha=.5)
            ax.set_title(['Fixed test','LCB'][i]+' · '+METRICS[j],fontsize=8.4)
            if i: ax.set_xlabel('Paired change',labelpad=2)
            if not j: ax.set_ylabel('Augmented models',fontsize=7.7,labelpad=4)
    pd.DataFrame(counts).to_csv(T/'rq3_histograms.csv',index=False)
    finish(fig,'rq3_histograms')


def publish(name,frame,digits=3):
    frame.to_csv(T/(name+'.csv'),index=False)
    rows = [list(frame.columns)]
    for row in frame.itertuples(index=False,name=None):
        rows.append(['--' if pd.isna(v) else f'{v:.{digits}f}' if isinstance(v,float) else display(str(v)) for v in row])
    lines = [r'\begin{tabular}{'+'l'+'r'*(len(rows[0])-1)+'}',r'\hline']
    for i,row in enumerate(rows):
        lines.append(' & '.join(row)+r' \\')
        if not i: lines.append(r'\hline')
    lines += [r'\hline',r'\end{tabular}']
    (T/(name+'.tex')).write_text('\n'.join(lines)+'\n')


def tables():
    g = pd.read_csv(S/'generator.csv').query("pool=='trio' and cohort=='full'")
    rates = g.pivot(index=['unit','benchmark','tasks','oracle'],columns='generator',values='correctness')
    publish('generator_correctness',rates[['DeepSeek','Qwen','Llama']].reset_index().rename(columns={
        'unit':'Population','benchmark':'Benchmark','tasks':'Tasks','oracle':'Oracle','DeepSeek':'DeepSeek-R1'}))
    dom = pd.read_csv(S/'dominance.csv')
    publish('selection_headroom',dom.rename(columns={'unit':'Population','pool':'Pool','tasks':'Tasks',
        'mixed':'Mixed','oracle':'Oracle','crash':'Crash detector','prior_model':'Generator success rate',
        'prior_model_nc':'Combined rule','headroom':'Headroom'}))
    perf = pd.read_csv(S/'performance.csv')
    variants = perf.query("analysis=='ICT' and benchmark=='MACRO' and method in ['ICT','NoTrace','AllTests']")
    publish('ict_variants',variants.pivot(index='method',columns='metric',values='estimate').reset_index().rename(
        columns=dict(zip(['method','auc','macro_pair','top1'],['Variant']+METRICS))))
    q = pd.read_csv(OUT/'rq1/performance.csv').query("aggregation=='equal-benchmark' and cohort=='full'")
    panel = pd.read_csv(OUT/'rq2/standalone_methods.csv').method.unique().tolist()
    selected = q[q.method.isin(panel+['prior_model','crash','prior_model_nc','lr_identity','lr_status'])]
    publish('rq1_performance',selected[['unit','method','auroc','pair_accuracy','top1']].set_axis(
        ['Population','Method']+METRICS,axis=1))
    gain = pd.read_csv(S/'augmentation_summary.csv').query('model==control and not matched')
    counts = gain.pivot(index=['unit','model','configurations'],columns='metric',values='positive')
    publish('augmentation_gains',counts.reset_index().set_axis(['Population','Model','Scores']+METRICS,axis=1))
    effects = pd.read_csv(S/'standalone_pool_contrasts.csv')
    ql = effects.query("unit=='external' and pool=='QL' and cohort=='full' and benchmark=='MACRO' and metric=='top1'")
    original = pd.read_csv(S/'contrasts.csv').query(
        "analysis=='pools' and unit=='external' and pool=='QL' and cohort=='full' and benchmark=='MACRO' and metric=='top1'")
    pd.concat([original,ql],ignore_index=True).to_csv(T/'qwen_llama_external.csv',index=False)


def paper_tables():
    import json
    config = json.loads((OUT.parents[1]/'config/analysis.json').read_text())
    d = pd.read_csv(OUT.parents[1]/'data/candidates/candidate_manifest.csv')
    bench = ['HumanEvalPlus','MBPP','BigCodeBench','LiveCodeBench']
    pop = d.groupby('benchmark').agg(Tasks=('task_id','nunique'),Candidates=('model','size'),
        Correct=('label_full','sum'),Crashes=('crashed','sum')).loc[bench]
    pct = 100*d.pivot_table(index='benchmark',columns='model',values='label_full')
    pop.loc['Total'] = pop.sum()
    pop = pop.join(pct[['DeepSeek','Qwen','Llama']]).rename(columns={'DeepSeek':'R1'})
    publish('dataset',pop.rename_axis('Benchmark').reset_index(),digits=1)
    settings = config['ict_eval']
    train = pd.DataFrame([
        ['Optimizer / weight decay',f"{settings['optimizer']} / {settings['weight_decay']}"],
        ['Encoder / head learning rate',f"{settings['encoder_lr']} / {settings['head_lr']}"],
        ['Batch size / maximum epochs',f"{settings['batch']} / {settings['epochs']}"],
        ['Early-stopping patience',str(settings['patience'])+' epochs'],
        ['Validation metric',settings['validation']],['Random seeds',', '.join(map(str,config['training_seeds']))]],
        columns=['Parameter','Setting'])
    publish('training',train)
    publish('instruments',pd.DataFrame(config['instruments'].items(),columns=['Instrument','Information']))

    points = pd.read_csv(OUT/'rq1/performance.csv',float_precision='round_trip')
    oof = points.query("unit=='oof' and cohort=='full' and aggregation=='equal-benchmark'")
    metrics = ['auroc','pair_accuracy','top1']
    wide = oof.set_index('method')[metrics]
    variants = pd.read_csv(T/'ict_variants.csv').set_index('Variant')
    for name in ('NoTrace','AllTests'):
        wide.loc[name]=variants.loc[name].values
    oracle = pd.read_csv(S/'dominance.csv').query("unit=='oof' and pool=='trio'").oracle.item()
    wide.loc['Oracle']=[np.nan,np.nan,oracle]
    order = ['prior_global','prior_benchmark','prior_model','prior_benchmark_model',
             'crash','prior_model_nc','lr_identity','lr_status','orig_mean','NoTrace','AllTests',
             'lever_s42','openia_s42','rankef_s42','diting_1p5b','diting_7b']
    order += [f'{strategy}_{generator}{context}' for generator in ('DeepSeek','Llama','Qwen')
              for strategy in ('vanilla','codejudge','icescore') for context in ('','_inputs','_trace')]
    publish('rq1_oof',wide.loc[order+['Oracle']].reset_index().set_axis(['Method']+METRICS,axis=1))

    changes = pd.read_csv(OUT/'rq3/paired_task_bootstrap_contrasts.csv',float_precision='round_trip')
    changes = changes.query("benchmark=='macro' and cohort=='full' and base=='M3'")
    names = {f'M3+orig_s{i}':f'Seed {i}' for i in config['training_seeds']}
    names['M5_seed_average']='Ensemble'
    changes = changes[changes.method.isin(names)]
    changes.to_csv(T/'rq3_ict.csv',index=False)
    lines = [r'\begin{tabular}{llccc}',r'\hline',
             r'Population & Configuration & $\Delta$ AUROC & $\Delta$ Pairwise accuracy & $\Delta$ Top-1 accuracy \\',r'\hline']
    for unit in ['fixed','external']:
        for name,title in names.items():
            cells = [display(unit),title]
            z = changes[(changes.unit==unit)&(changes.method==name)].set_index('metric')
            for metric in ['auc','macro_pair','top1']:
                r = z.loc[metric]
                star = '^{*}' if name.startswith('M3+') and r.p_adjusted<.05 and r.estimate>0 else ''
                cells.append(f'${r.estimate:.3f}{star}\\ [{r.lo:.3f},{r.hi:.3f}]$')
            lines.append(' & '.join(cells)+r' \\')
    lines += [r'\hline',r'\end{tabular}']
    (T/'rq3_ict.tex').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    F.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
                         'axes.grid':True,'axes.grid.axis':'y','grid.alpha':.2,'font.size':9})
    figures()
    tables()
    paper_tables()
