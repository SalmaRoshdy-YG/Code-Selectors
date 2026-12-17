"""Reconstruct recorded status and summarize measured exposure and representation limits."""
from common import K, man, read, save
import numpy as np
import pandas as pd


def main():
    fields = read('data/candidates/execution.csv')
    a = man[K + ['label_full','crashed','exposed_pass_frac','no_code']].merge(
        fields, on=K, validate='1:1').rename(columns={
            'label_full':'label', 'crashed':'status', 'exposed_pass_frac':'exposed',
            'detector_flag':'reconstructed'})
    assert len(a) == len(man) == len(fields)
    assert a.component.eq(a.benchmark.map({'HumanEvalPlus':'call_failed','MBPP':'call_failed',
        'BigCodeBench':'test_errored','LiveCodeBench':'lcb_exposed_crash'})).all()
    assert a[['no_code','reconstructed']].isin([0,1]).all().all()
    a['status_from_components'] = a.reconstructed | a.no_code
    assert a.status.eq(a.status_from_components).all()
    a['mismatch'] = a.reconstructed.ne(a.status)
    a['all_markers'] = (a.n_exposed == a.return_or_stdout_slots) & (a.trace_slots == a.n_exposed)
    a['complete_short_stdout'] = (a.short_success_stdout == a.n_exposed) & a.common_inputs
    a['all_generators_markers'] = a.groupby('task_id').all_markers.transform('all')
    a['all_generators_stdout'] = a.groupby('task_id').complete_short_stdout.transform('all')
    save(a,'status_components')
    totals = a.groupby(['benchmark','component']).agg(candidates=('model','size'),tasks=('task_id','nunique'),
        crashes=('status','sum'),mismatches=('mismatch','sum'),exposed_slots=('n_exposed','sum'),
        trace_slots=('trace_slots','sum'),markers=('return_or_stdout_slots','sum'),
        common_input_tasks=('common_inputs',lambda x:x.sum()/3),
        all_markers_tasks=('all_generators_markers',lambda x:x.sum()/3),
        short_stdout_tasks=('all_generators_stdout',lambda x:x.sum()/3)).reset_index()
    save(totals,'execution_availability')
    lever = read('data/candidates/lever_coverage.csv').merge(a,on=K,validate='1:1')
    assert len(lever) == len(man)
    budgets = read('data/candidates/trace_budgets.csv')
    limits = lever.groupby('benchmark').agg(n_rows=('model','size'),
        lever_truncated=('input_truncated','sum'),lever_fraction=('input_truncated','mean')).reset_index()
    limits = limits.merge(budgets,on=['benchmark','n_rows'],validate='1:1')
    assert len(limits) == man.benchmark.nunique()
    save(limits,'representation_limits')
    x = read('data/candidates/lcb_coverage.csv').merge(lever,on=K,validate='1:1')
    assert len(x) == 1833 and x.common_inputs.all()
    assert x.n_total.eq(x.n_total_label.clip(upper=100)).all()
    assert x.n_used.eq((x.n_total*.5).round().clip(lower=1)).all()
    for col in ['n_visible','n_total_label','n_used']:
        assert x.groupby('task_id')[col].nunique().eq(1).all()
    for col in ['n_exec_results','n_exposed','trace_slots','input_slots']:
        assert x.n_used.eq(x[col]).all()
    t = x.drop_duplicates('task_id')
    save([dict(tasks=len(t),candidates=len(x),available=t.n_total_label.sum(),
        largest=t.n_total_label.max(),capped=(t.n_total_label>100).sum(),
        exposed=t.n_used.sum(),max_exposed=t.n_used.max(),candidate_slots=x.n_used.sum(),
        beyond_public=(t.n_used>t.n_visible).sum(),above_judge_limit=(t.n_used>6).sum())],'lcb_coverage')


if __name__ == '__main__':
    main()
