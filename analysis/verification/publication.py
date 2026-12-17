"""Cross-check paper panels using reference points, candidate fields and independent rankings."""
from pathlib import Path
import hashlib
import json
import zlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/generated'
REF = ROOT/'results/reference'
R = OUT/'sensitivity/ranking'
KEY = ['benchmark','model','task_id','sol_idx']


def read(path):
    return pd.read_csv(path,low_memory=False,float_precision='round_trip')


def check_records():
    m = read(ROOT/'data/candidates/candidate_manifest.csv')
    assert m.groupby('task_id').size().eq(3).all() and m.groupby('task_id').model.nunique().eq(3).all()
    assert m.split.value_counts().to_dict()==dict(train=4005,val=498,test=507,heldout=1833)
    assert m.outer.ge(0).sum()==5010 and m.outer.lt(0).equals(m.benchmark.eq('LiveCodeBench'))
    for col in ['split','outer']+[f'cv{i}' for i in range(5)]:
        assert m.groupby('task_id')[col].nunique().eq(1).all()
    for i in range(5):
        assert m[f'cv{i}'].eq('test').equals(m.outer.eq(i))
    e = read(ROOT/'data/candidates/execution.csv')
    t = m.merge(e,on=KEY,validate='one_to_one')
    assert len(t)==len(m)==len(e)
    assert t[['detector_flag','no_code']].max(axis=1).eq(t.crashed).all()
    raw = read(R/'status_components.csv').set_index(KEY).sort_index()
    assert raw.status_from_components.eq(m.set_index(KEY).sort_index().crashed).all()
    assert raw.reconstructed.eq(e.set_index(KEY).sort_index().detector_flag).all()
    lcb = read(ROOT/'data/candidates/lcb_coverage.csv')
    assert len(lcb)==1833 and lcb.groupby('task_id').size().eq(3).all()
    assert all(r.n_used==max(1,round(min(100,r.n_total_label)/2)) for r in lcb.itertuples())
    assert len(read(ROOT/'data/partitions/validation_scores.csv'))==498


def check_panels():
    ref = read(REF/'primary_corrected_points.csv').query("benchmark=='macro' and cohort=='full'")
    panel = read(OUT/'rq2/standalone_methods.csv')
    corr = read(OUT/'rq2/standalone_metric_agreement.csv')
    aug = read(OUT/'rq2/augmented_metric_agreement.csv')
    ranks = read(OUT/'rq2/metric_rank_correlations.csv').query("cohort=='full'")
    pd.testing.assert_frame_equal(aug,ranks.reset_index(drop=True),check_exact=True)
    methods = {'orig_mean','lever_s42','openia_s42','rankef_s42','diting_1p5b','diting_7b'}
    judges = {c for c in read(ROOT/'data/predictions/oof_predictions.csv') if c.startswith(('vanilla_','icescore_','codejudge_'))}
    assert len(judges)==27 and len(panel)==99 and len(corr)==9
    metrics=['auroc','pair_accuracy','top1']
    # The reported pool panel and the Table IV sensitivity have different membership.
    reported = (methods - {'orig_mean','diting_7b'}) | {'orig_s42','notrace_s42'}
    controls = {'prior_model','prior_model_nc','crash'}
    table = read(OUT/'tables/qwen_llama_external.csv')
    assert set(table.analysis)=={'pools','standalone'}
    for name, prefix, panel_methods in [('pools','',reported), ('standalone','standalone_pool_',methods)]:
        expected = panel_methods | judges
        perf = read(R/(prefix+'performance.csv'))
        groups = perf[perf.analysis==name].groupby(['unit','pool','cohort'])
        assert set(groups.groups)=={(u,p,c) for u in ('fixed','external','oof')
                                    for p in ('trio','DQ','DL','QL')
                                    for c in ('full','recorded_nc','exposed_pass_nc')}
        for _, sub in groups:
            assert set(sub.method)==expected | controls
        contrasts = read(R/(prefix+'contrasts.csv'))
        source = contrasts[contrasts.analysis==name].query(
            "unit=='external' and pool=='QL' and cohort=='full' and benchmark=='MACRO' and metric=='top1'")
        actual = table[table.analysis==name]
        keys = ['method','baseline']
        pd.testing.assert_frame_equal(actual.set_index(keys).sort_index(),
                                      source.set_index(keys).sort_index(),rtol=0,atol=1e-12)
        combined = actual[actual.baseline=='prior_model_nc']
        assert set(combined.method)==expected and combined.method.is_unique

    for u in ('fixed','external','oof'):
        raw = ref[ref.unit==u].set_index('method').rename(columns={'auc':'auroc','pair':'pair_accuracy'})
        actual = panel[panel.unit==u].set_index('method')[metrics]
        assert set(actual.index)==methods|judges
        points = raw.loc[actual.index,metrics].copy()
        points.loc['orig_mean']=raw.loc[['orig_s42','orig_s43','orig_s44'],metrics].mean()
        np.testing.assert_allclose(actual,points,atol=1e-12,rtol=0)
        matrix = points.rank().corr()
        comparisons=corr[corr.unit==u]
        assert len(comparisons)==3 and comparisons.n_configurations.eq(33).all()
        for row in comparisons.itertuples():
            assert abs(matrix.loc[row.metric_a,row.metric_b]-row.spearman)<1e-12
    for u,n in [('fixed',47),('external',42)]:
        source=read(ROOT/f'data/augmentation/predictions_{u}.csv')
        complete={c[5:] for c in source if c.startswith('base_')}
        expected={s for s in complete if not s.startswith('codescore_')}
        assert len(expected)==n and len(complete)==(50 if u=='fixed' else 42)
        assert (complete-expected)==({f'codescore_nl_s{i}' for i in (42,43,44)} if u=='fixed' else set())
        expected_fits={'M3+'+s for s in expected}
        effects=read(OUT/'tables/rq3_all_paired_effects.csv')
        matched=effects[effects.unit==u]
        assert set(matched.method)==expected_fits and len(matched)==3*n
        assert aug[aug.unit==u].n_configurations.eq(n).all()
        for parent in ['G','M2','M3','P1','P2']:
            fits=read(R/f'fits_{u}.csv')
            assert set(fits.method[fits.method.str.startswith(parent+'+')])=={parent+'+'+s for s in expected}
    ensemble=read(OUT/'sensitivity/m2_augmentation_effects.csv')
    reference=read(REF/'sensitivity_m2_augmentation_effects.csv')
    cols=['unit','benchmark','aggregation','baseline','metric','score','method']
    both=ensemble.merge(reference,on=cols,validate='1:1')
    assert len(both)==len(ensemble)==len(reference)
    for c in ['effect','lo','hi','p_boot','p_bh_exploratory']:
        np.testing.assert_allclose(both[c+'_x'],both[c+'_y'],rtol=0,atol=1e-12,equal_nan=True)


def check_artifacts():
    hashes=json.loads((REF/'statistical_outputs.json').read_text())
    for name,digest in hashes['ranking'].items():
        assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest,name
    for name,digest in hashes['figure_content'].items():
        raw=(OUT/'figures'/name).read_bytes()
        # Matplotlib writes the single page's vector drawing commands first.
        stream=raw.split(b'\nstream\n',1)[1]
        assert hashlib.sha256(zlib.decompress(stream)).hexdigest()==digest,name
    for name in ['dataset','training','instruments','rq1_oof','rq3_ict']:
        assert (OUT/'tables'/f'{name}.tex').stat().st_size>0
        assert not read(OUT/'tables'/f'{name}.csv').empty
    for name in ['verification','verification_bootstrap']:
        assert json.loads((R/(name+'.json')).read_text())['status']=='PASS'


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable Python assertions')
    check_records()
    check_panels()
    check_artifacts()
    print('Partitions, execution status, rank panels, ensemble contrasts, tables and figure streams passed.')
