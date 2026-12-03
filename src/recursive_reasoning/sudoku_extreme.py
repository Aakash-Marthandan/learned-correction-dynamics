"""Research implementation; see docs/PROVENANCE.md and third_party/NOTICE.md."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
import ast
from . import grid as G
from . import sudoku as SU
N = SU.N
BOX = SU.BOX
COLS = ('source', 'question', 'answer', 'rating')

def str_to_grid(s: str) -> np.ndarray:
    assert len(s) == N * N, f'expected 81 chars, got {len(s)}'
    return np.array([0 if ch == '.' else int(ch) for ch in s], dtype=np.int8).reshape(N, N)

def grid_to_str(g: np.ndarray) -> str:
    return ''.join(('.' if v == 0 else str(int(v)) for v in np.asarray(g).ravel()))

def count_rows(path) -> int:
    n = 0
    with open(path, newline='') as f:
        r = csv.reader(f)
        header = next(r)
        assert tuple(header) == COLS, header
        for _ in r:
            n += 1
    return n

def read_rows(path, *, indices=None, limit=None):
    with open(path, newline='') as f:
        r = csv.reader(f)
        header = next(r)
        assert tuple(header) == COLS, header
        for i, row in enumerate(r):
            if limit is not None and i >= limit:
                return
            if indices is not None and i not in indices:
                continue
            src, q, a, rating = row
            yield (i, src, str_to_grid(q), str_to_grid(a), int(rating))

def subsample_indices(n_total: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_total, size=k, replace=False))

def augment(puz: np.ndarray, sol: np.ndarray, rng: np.random.Generator, *, digit: bool=False):
    p, s = (np.asarray(puz, np.int8), np.asarray(sol, np.int8))
    if rng.random() < 0.5:
        p, s = (p.T.copy(), s.T.copy())
    bands = rng.permutation(BOX)
    rows = np.concatenate([b * BOX + rng.permutation(BOX) for b in bands])
    stacks = rng.permutation(BOX)
    cols = np.concatenate([b * BOX + rng.permutation(BOX) for b in stacks])
    p, s = (p[rows][:, cols], s[rows][:, cols])
    if digit:
        dmap = np.concatenate([[0], rng.permutation(N) + 1]).astype(np.int8)
        p, s = (dmap[p], dmap[s])
    return (np.ascontiguousarray(p), np.ascontiguousarray(s))

def orbit_batch(key, x, y):
    import jax
    import jax.numpy as jnp
    B = x.shape[0]
    k_t, k_b, k_r, k_s, k_c = jax.random.split(key, 5)
    tr = jax.random.bernoulli(k_t, 0.5, (B,))
    bands = jnp.argsort(jax.random.uniform(k_b, (B, BOX)), axis=-1)
    rows_in = jnp.argsort(jax.random.uniform(k_r, (B, BOX, BOX)), axis=-1)
    stacks = jnp.argsort(jax.random.uniform(k_s, (B, BOX)), axis=-1)
    cols_in = jnp.argsort(jax.random.uniform(k_c, (B, BOX, BOX)), axis=-1)
    rows = (bands[:, :, None] * BOX + rows_in).reshape(B, N)
    cols = (stacks[:, :, None] * BOX + cols_in).reshape(B, N)

    def one(g, t, r, c):
        g = jnp.where(t, g.T, g)
        return g[r][:, c]
    act = jax.vmap(one)
    return (act(x, tr, rows, cols), act(y, tr, rows, cols))

def prepare(train_csv, test_csv, out_npz, *, k: int=1000, n_val: int=64, seed: int=0, test_limit: int | None=None) -> dict:
    n_train = count_rows(train_csv)
    idx = subsample_indices(n_train, k + n_val, seed)
    keep = set((int(i) for i in idx))
    tr_q, tr_a, tr_r, tr_i = ([], [], [], [])
    for i, _, q, a, r in read_rows(train_csv, indices=keep):
        tr_q.append(q)
        tr_a.append(a)
        tr_r.append(r)
        tr_i.append(i)
    assert len(tr_q) == k + n_val, (len(tr_q), k + n_val)
    te_q, te_a, te_r, te_s = ([], [], [], [])
    for _, src, q, a, r in read_rows(test_csv, limit=test_limit):
        te_q.append(q)
        te_a.append(a)
        te_r.append(r)
        te_s.append(src)
    te_set = {grid_to_str(q) for q in te_q}
    assert not any((grid_to_str(q) in te_set for q in tr_q)), 'train/test overlap'
    srcs = sorted(set(te_s))
    s_id = {s: i for i, s in enumerate(srcs)}
    meta = dict(seed=seed, k=k, n_val=n_val, n_train_file=n_train, n_test=len(te_q), train_csv=str(train_csv), test_csv=str(test_csv))
    np.savez_compressed(out_npz, train_q=np.stack(tr_q[:k]), train_a=np.stack(tr_a[:k]), train_rating=np.asarray(tr_r[:k], np.int32), train_row=np.asarray(tr_i[:k], np.int64), val_q=np.stack(tr_q[k:]), val_a=np.stack(tr_a[k:]), val_rating=np.asarray(tr_r[k:], np.int32), test_q=np.stack(te_q), test_a=np.stack(te_a), test_rating=np.asarray(te_r, np.int32), test_source=np.asarray([s_id[s] for s in te_s], np.int16), source_names=np.asarray(srcs), meta=np.asarray([repr(meta)]))
    return meta

def load_prepared(npz_path):
    z = np.load(npz_path, allow_pickle=False)
    meta = ast.literal_eval(str(z['meta'][0]))
    return {k: z[k] for k in z.files if k != 'meta'} | {'meta': meta}

def stratified_subsample(ratings: np.ndarray, n: int, seed: int, bins: int=8):
    rng = np.random.default_rng(seed)
    ratings = np.asarray(ratings)
    order = np.argsort(ratings, kind='stable')
    rank = np.empty(len(ratings), dtype=np.int64)
    rank[order] = np.arange(len(ratings))
    b_of = rank * bins // max(len(ratings), 1)
    per = [n // bins + (1 if i < n % bins else 0) for i in range(bins)]
    out = []
    for b in range(bins):
        pool = np.where(b_of == b)[0]
        out.extend(rng.choice(pool, size=min(per[b], len(pool)), replace=False))
    return np.sort(np.asarray(out, dtype=np.int64))

def build_corpus_extreme(npz_path, *, n_aug: int=100, seed: int=0, digit_aug: bool=False, limit_base: int | None=None, layout: str='origin'):
    from .episodic import Corpus
    d = load_prepared(npz_path)
    q, a = (d['train_q'], d['train_a'])
    if limit_base is not None:
        q, a = (q[:limit_base], a[:limit_base])
    rng = np.random.default_rng(seed + 7777)
    ext = SU.layout_extent(layout)
    stride = SU.BOX4 if layout == 'box4' else 1
    xs, ys = ([], [])
    for p_, s_ in zip(q, a):
        xs.append(SU.place_layout(p_, layout))
        ys.append(SU.place_layout(s_, layout))
        for _ in range(n_aug):
            pa, sa = augment(p_, s_, rng, digit=digit_aug)
            xs.append(SU.place_layout(pa, layout))
            ys.append(SU.place_layout(sa, layout))
    P = len(xs)
    bound = SU.layout_canvas(layout) - ext
    corpus = Corpus(task_ids=('sudoku',), x=np.stack(xs).astype(np.int32), y=np.stack(ys).astype(np.int32), tidx=np.zeros(P, dtype=np.int32), starts=np.asarray([0, P], dtype=np.int32), bound_h=np.full(P, bound, dtype=np.int32), bound_w=np.full(P, bound, dtype=np.int32), off_stride=stride)
    val_pairs = [(np.asarray(p_, np.int8), np.asarray(s_, np.int8)) for p_, s_ in zip(d['val_q'], d['val_a'])]
    return (corpus, [(0, 'sudoku', val_pairs)])
