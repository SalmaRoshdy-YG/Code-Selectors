"""Small local data accessor for the released candidate manifest."""
from pathlib import Path
import pandas as pd
K=['benchmark','model','task_id','sol_idx']
def manifest():
    root=Path(__file__).resolve().parents[1]
    d=pd.read_csv(root/'data/candidates/candidate_manifest.csv')
    if len(d)!=6843 or d[K].duplicated().any():
        raise ValueError('Candidate manifest failed population/key validation')
    return d


def manuscript_family(frame):
    """Exclude CodeScore before adjustment, retaining other exploratory contrasts."""
    return frame[frame.unit.isin(['fixed', 'external'])
                 & ~frame.method.str.startswith('M3+codescore_')]


def manuscript_scores(frame):
    """Select fitted single-score augmentations for manuscript RQ2 and RQ3."""
    family = manuscript_family(frame)
    return family[family.method.str.startswith('M3+')]
