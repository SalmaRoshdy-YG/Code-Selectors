#!/usr/bin/env python3
"""Recreate frozen-prediction statistical analyses and publication assets."""
from pathlib import Path
import os, subprocess, sys, time
ROOT=Path(__file__).resolve().parent
PY=sys.executable
import tempfile


def reproduce(kernel):
    env = dict(os.environ, CLUSTER_LIB=str(kernel), PYTHONDONTWRITEBYTECODE='1',
               OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
               PYTHONPATH=os.pathsep.join([str(ROOT),str(ROOT/'src')]))
    subprocess.run(['g++','-O3','-shared','-fPIC',str(ROOT/'analysis/metrics/cluster.cpp'),
                    '-o',str(kernel)],check=True,cwd=ROOT)
    subprocess.run([PY,str(ROOT/'tests/test_invariants.py')],cwd=ROOT,check=True,env=env)
    if '--quick' in sys.argv:
        print('Quick checks passed.')
        return
    ranking=['execution','fit','evaluate','pools','judges','diagnostics','summarize',
             'verify','verify_bootstrap','verify_delivery']
    for label,script in [
        ('RQ1: all frozen evaluators, baselines, cohorts and paired task bootstraps','analysis/rq1/reproduce_rq1.py'),
        ('RQ3: task-disjoint fitted score augmentation and uncertainty','analysis/rq3/reproduce_rq3.py'),
        ('Crash-independent post-hoc sensitivity analysis','analysis/sensitivity/reproduce_sensitivity.py'),
        ('Independent 208-check crash-independent verification','analysis/verification/verify_crash_independent.py'),
        ('BigCodeBench disputed-label sensitivity','analysis/sensitivity/reproduce_bcb_label_sensitivity.py'),
        ('BigCodeBench independent sensitivity verification','analysis/verification/verify_bcb_sensitivity.py'),
        ('RQ2: metric agreement and within-generator discrimination','analysis/rq2/reproduce_rq2.py'),
        *[(f'Sensitivity analysis ({stage})',f'analysis/sensitivity/ranking/{stage}.py')
          for stage in ranking],
        ('Publication tables and vector figures','analysis/generate_publication.py'),
        ('Manuscript figures and tables','analysis/manuscript.py')]:
        print(f'[{label}]',flush=True)
        subprocess.run([PY,str(ROOT/script)],cwd=ROOT,check=True,env=env)
    print('All analyses completed. Results are under results/generated/; data and results/reference/ are unchanged.',flush=True)
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Reproduction requires enabled assertions')
    with tempfile.TemporaryDirectory() as work:
        reproduce(Path(work)/'cluster.so')
