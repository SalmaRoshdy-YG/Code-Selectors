"""Evaluate the RQ2 standalone panel on the same pools as the seed-specific comparisons."""
from common import *
from evaluate import block


def run():
    seeds = ['orig_s42','orig_s43','orig_s44']
    retain = ['lever_s42','rankef_s42','openia_s42','diting_1p5b'] + judges
    methods = controls + seeds + ['diting_7b']
    comparisons = [(m,b) for m in ('orig_mean','diting_7b') for b in controls]
    old = load('contrasts').query("analysis=='pools'")
    frames = [old[old.method.isin(retain+controls)]]
    extra = []
    for u in units:
        d = inputs(u)
        for pool,families in pools.items():
            x = d[d.model.isin(families)]
            nc = x[x.crashed==0]
            for cohort,z in [('full',x),('recorded_nc',nc),('exposed_pass_nc',nc[nc.exposed_pass_frac==1])]:
                perf,eff,_,_ = block(u,'standalone',pool,cohort,z,methods,comparisons)
                frames.append(pd.DataFrame(eff))
                extra.extend(row for row in perf if row['method'] in ['orig_mean','diting_7b'])
    effects = pd.concat(frames,ignore_index=True).assign(analysis='standalone')
    save(bh(effects,['unit']),'standalone_pool_contrasts')
    points = load('performance').query("analysis=='pools'")
    points = pd.concat([points[points.method.isin(retain+controls)],pd.DataFrame(extra)],ignore_index=True)
    assert points.groupby(['unit','pool','cohort']).method.nunique().eq(36).all()
    save(points.assign(analysis='standalone'),'standalone_pool_performance')


if __name__=='__main__':
    run()
