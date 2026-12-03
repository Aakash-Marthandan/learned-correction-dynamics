#!/usr/bin/env python3
"""Build the 10,000-puzzle validation pool used by the initialization studies (Section 5, A.3.4, A.11).

Draws puzzles (seed 20260914) from the Sudoku-Extreme training file, outside the 1,000 training
rows and all 512 monitor rows, and checks that none appears in the training, monitor or test sets.
The output copies every array of the monitor file and replaces only the validation arrays.

    python scripts/make_validation_pool.py --npz data/sudoku_extreme/sudoku_extreme_seed0_mon512.npz \
        --train-csv data/sudoku_extreme/train.csv --out data/sudoku_extreme/sudoku_extreme_seed0_val10k.npz

The studies use the first 128 rows. Adapted from the archived original,
evidence/attention/original_sources/sx_make_valset.py.
"""
from __future__ import annotations

import argparse
import ast
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from recursive_reasoning import sudoku_extreme as SX


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--npz', required=True, help='the 512-puzzle monitor file (scripts/make_monitor_set.py)')
    ap.add_argument('--train-csv', required=True, help="Sudoku-Extreme's train.csv")
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=10000)
    ap.add_argument('--seed', type=int, default=20260914)
    a = ap.parse_args()
    t0 = time.time()
    z = np.load(a.npz, allow_pickle=False)
    base = {k: z[k] for k in z.files}
    meta = ast.literal_eval(str(base['meta'][0]))
    n_train = int(meta['n_train_file'])
    used = np.union1d(base['train_row'].astype(np.int64), base['val_row'].astype(np.int64))
    assert len(used) == len(base['train_row']) + len(base['val_row']), 'training and monitor rows overlap'
    rng = np.random.default_rng(a.seed)
    pool = np.setdiff1d(np.arange(n_train), used, assume_unique=False)
    new_idx = np.sort(rng.choice(pool, size=a.n, replace=False))
    assert not np.intersect1d(new_idx, used).size
    rows = {}
    for i, _, q, ans, r in SX.read_rows(a.train_csv, indices=set(int(i) for i in new_idx)):
        rows[int(i)] = (q, ans, r)
    assert len(rows) == a.n, (len(rows), a.n)
    q_new = np.stack([rows[int(i)][0] for i in new_idx]).astype(np.int8)
    a_new = np.stack([rows[int(i)][1] for i in new_idx]).astype(np.int8)
    r_new = np.asarray([rows[int(i)][2] for i in new_idx], np.int32)
    s_new = {SX.grid_to_str(g) for g in q_new}
    for name in ('train_q', 'val_q', 'test_q'):
        hits = sum(1 for g in base[name] if SX.grid_to_str(g) in s_new)
        assert hits == 0, f'{hits} validation puzzles also appear in {name}'
    ok = (a_new >= 1).all() and all(((q == 0) | (q == s)).all() for q, s in zip(q_new, a_new))
    assert ok, 'a validation answer does not match its givens'
    out = dict(base)
    out['val_q'], out['val_a'], out['val_rating'], out['val_row'] = q_new, a_new, r_new, new_idx.astype(np.int64)
    meta2 = dict(meta, n_val=a.n, valset_seed=a.seed, valset_n=a.n,
                 valset_excludes='train_row + the 512 monitor rows', base_npz=str(a.npz))
    out['meta'] = np.asarray([repr(meta2)])
    np.savez_compressed(a.out, **out)
    print(f'wrote {a.out}: {a.n} validation rows (seed {a.seed}; {len(s_new)} unique puzzles); '
          f'training and test arrays unchanged; {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
