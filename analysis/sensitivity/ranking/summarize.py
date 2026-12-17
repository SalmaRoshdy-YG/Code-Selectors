from common import *
def summarize():
    e=load('contrasts');e=e[e.benchmark=='MACRO'].copy()
    e['gain']=e.estimate.gt(1e-12)
    e['loss']=e.estimate.lt(-1e-12)
    e['sig_gain']=e.gain&e.bh.lt(.05)
    e['sig_loss']=e.loss&e.bh.lt(.05)
    def stats(t,cols):
        return t.groupby(cols).agg(configurations=('method','size'),defined=('estimate','count'),positive=('gain','sum'),
              negative=('loss','sum'),significant_positive=('sig_gain','sum'),significant_negative=('sig_loss','sum'),
              min_delta=('estimate','min'),median_delta=('estimate','median'),max_delta=('estimate','max')).reset_index()
    pool=e[(e.analysis=='pools')&e.method.isin(six+judges)]
    save(stats(pool,['unit','cohort','pool','baseline','metric']),'pool_summary')
    aug=e[(e.analysis=='augmentation')&~e.method.str.contains('seed_|M6')&e.method.str.contains(r'\+')].copy()
    aug['model']=aug.method.str.split('+').str[0]
    aug['control']=aug.baseline.str.split('+').str[0]
    aug['matched']=aug.baseline.str.contains(r'\+')
    save(stats(aug,['unit','model','control','matched','metric']),'augmentation_summary')
    g=load('generator')
    g['error_rescue_fraction']=g.wrong_with_alternative/g.wrong.replace(0,np.nan)
    cols=['unit','pool','cohort','generator']
    raw=g.groupby(cols)[['tasks','mixed','eligible','correct','prior_in_max','prior_credit','wrong_with_alternative','wrong']].sum()
    raw['pooled_correctness']=raw.correct/raw.eligible
    raw['pooled_prior_share']=raw.prior_credit/raw.tasks
    raw['pooled_fraction_of_errors_recoverable']=raw.wrong_with_alternative/raw.wrong.replace(0,np.nan)
    save(raw.join(g.groupby(cols)[['correctness','prior_share','missed_fraction','oracle','error_rescue_fraction']].mean().add_prefix('macro_')).reset_index(),'generator_summary')
    p=load('performance').query("analysis=='pools' and benchmark=='MACRO' and cohort=='full'")
    a=p[p.method.isin(controls)&p.metric.eq('top1')].pivot(index=['unit','pool','tasks','mixed','oracle'],columns='method',values='estimate').reset_index()
    a['headroom']=a.oracle-a.prior_model_nc
    save(a,'dominance')
    j=load('judge_contrasts').query("benchmark=='MACRO'").copy()
    j['family']=j.method.str.split('_').str[1]
    j['pos']=j.estimate>1e-12
    j['sig_pos']=j.pos&j.bh.lt(.05)
    j['sig_neg']=j.estimate.lt(-1e-12)&j.bh.lt(.05)
    save(j.groupby(['unit','label','family','measure']).agg(defined=('estimate','count'),median=('estimate','median'),
        positive=('pos','sum'),significant_positive=('sig_pos','sum'),significant_negative=('sig_neg','sum'),min_tasks=('tasks','min')).reset_index(),'judge_summary')
    selection=load('selection')
    changes=selection[(selection.analysis=='augmentation')&(selection.scale=='total')&~selection.method.str.contains('seed_|M6')&
                      (selection.method.str.split('+').str[0]==selection.baseline)]
    save(changes.groupby(['unit','baseline']).agg(configurations=('method','size'),no_set_change=('changed',lambda x:(x==0).sum()),
                median_changed=('changed','median'),max_changed=('changed','max'),median_improved=('improved','median'),
                median_worsened=('worsened','median'),median_neutral=('neutral','median'),median_net=('net','median')).reset_index(),'selection_summary')
if __name__=='__main__':summarize()
