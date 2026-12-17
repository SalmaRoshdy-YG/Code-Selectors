"""Canonical 5-fold split files for ALL out-of-fold baselines (same folds + inner-val as ICT-Eval's run_tb.py --kfold 5).
Format = baselines/splits.json ({benchmark: {task_id: split}}): fold k -> 'test', inner-val -> 'val', rest -> 'train';
LiveCodeBench entries copied unchanged from splits.json (every baseline already treats LCB as held out)."""
import json, random
import pandas as pd
import run_tb as T
K = 5
base = json.load(open(f"{T.DATA_DIR}/baselines/splits.json"))
fold_of = T.nb_fold_of(K, T.NB_SEED)
for k in range(K):
    tr_tids = sorted(t for t, f in fold_of.items() if f != k)        # = sorted unique task ids of the pool rows
    rng = random.Random(T.NB_SEED + 100 + k); rng.shuffle(tr_tids)
    val = set(tr_tids[:max(1, len(tr_tids) // 10)])
    out = {}
    for b, m in base.items():
        if b not in T.KFOLD_BENCHES: out[b] = dict(m); continue
        out[b] = {t: ("test" if fold_of[t] == k else "val" if t in val else "train") for t in m}
    json.dump(out, open(f"{T.DATA_DIR}/baselines/folds/splits_fold{k}.json", "w"), indent=1)
    c = pd.Series([s for b in T.KFOLD_BENCHES for s in out[b].values()]).value_counts().to_dict()
    print(k, c)
