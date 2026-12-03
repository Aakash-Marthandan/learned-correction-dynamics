"""Research implementation; see docs/PROVENANCE.md and third_party/NOTICE.md."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import jax
import jax.numpy as jnp
from recursive_reasoning import grid as G

@dataclass(frozen=True)
class Corpus:
    task_ids: tuple[str, ...]
    x: np.ndarray
    y: np.ndarray
    tidx: np.ndarray
    starts: np.ndarray
    bound_h: np.ndarray
    bound_w: np.ndarray
    off_stride: int = 1

def build_sudoku_corpus(n_train: int, *, n_val: int=64, seed: int=0, givens: int=30, givens_hi: int | None=None):
    from . import sudoku as SU
    rng = np.random.default_rng(seed)

    def draw():
        g = givens if givens_hi is None else int(rng.integers(givens, givens_hi + 1))
        return SU.sample(rng, g)
    pairs = [draw() for _ in range(n_train + n_val)]
    train_pairs, val_pairs = (pairs[:n_train], pairs[n_train:])
    seen = {p.tobytes() for p, _ in train_pairs}
    assert not any((p.tobytes() in seen for p, _ in val_pairs)), 'sudoku val puzzle collided with train — rng stream reuse'
    xs, ys, tidx, bh, bw = ([], [], [], [], [])
    for x, y in train_pairs:
        xs.append(G.place(x))
        ys.append(G.place(y))
        tidx.append(0)
        bh.append(G.CANVAS - SU.N)
        bw.append(G.CANVAS - SU.N)
    corpus = Corpus(task_ids=('sudoku',), x=np.stack(xs).astype(np.int32), y=np.stack(ys).astype(np.int32), tidx=np.asarray(tidx, dtype=np.int32), starts=np.asarray([0, len(xs)], dtype=np.int32), bound_h=np.asarray(bh, dtype=np.int32), bound_w=np.asarray(bw, dtype=np.int32))
    return (corpus, [(0, 'sudoku', val_pairs)])

def _task_pairs(task_id: str, include_queries: bool):
    eps = G.load_task(task_id)
    pairs = list(eps[0].support)
    if include_queries:
        pairs += [(ep.query_x, ep.query_y) for ep in eps if ep.query_y is not None]
    return pairs

def build_corpus(exclude: frozenset[str], *, n_val: int=20, seed: int=0, split: str='training', limit: int | None=None, val_ids: list[str] | None=None, orbit_n: int=1, conceptarc: bool=False, exclude_ca: frozenset[str]=frozenset(), rearc_families: list[str] | None=None, rearc_per_family: int=20, rearc_seed: int=0):
    ids = [t for t in G.list_task_ids(split) if t not in exclude]
    if limit is not None:
        ids = ids[:limit]
    if val_ids is not None:
        wanted = set(val_ids)
        val_flags = [t in wanted for t in ids]
        missing = wanted - {t for t in ids if t in wanted}
        if missing:
            raise ValueError(f'val_ids not in corpus: {sorted(missing)}')
    else:
        rng = np.random.default_rng(seed)
        n_val = min(n_val, len(ids))
        vs = set(rng.choice(len(ids), size=n_val, replace=False).tolist())
        val_flags = [i in vs for i in range(len(ids))]
    base = []
    for task_id, is_val in zip(ids, val_flags):
        pairs = _task_pairs(task_id, include_queries=not is_val)
        qs = []
        if is_val:
            eps = G.load_task(task_id)
            qs = [(ep.query_x, ep.query_y) for ep in eps if ep.query_y is not None]
        base.append((task_id, pairs, is_val, qs))
    if conceptarc:
        for tid, path, concept in G.list_conceptarc():
            if tid in exclude_ca:
                continue
            eps = G.load_task_file(path, tid)
            pairs = list(eps[0].support) + [(e.query_x, e.query_y) for e in eps if e.query_y is not None]
            base.append((tid, pairs, False, []))
    if rearc_families:
        from recursive_reasoning import rearc as R
        rrng = np.random.default_rng(rearc_seed)
        for fam in rearc_families:
            got = []
            for _ in range(rearc_per_family):
                p = R.sample_instance(fam, rrng)
                if p is not None:
                    got.append(p)
            if got:
                base.append((f're_{fam}', got, False, []))
    expanded = []
    for tid, pairs, is_val, qs in base:
        expanded.append((tid, pairs, is_val, qs))
        if tid.startswith('re_'):
            continue
        for k in range(1, orbit_n):
            import zlib
            trng = np.random.default_rng(zlib.crc32(f'{tid}|{k}'.encode()))
            tr = G.sample_orbit(trng, 2)[1]
            vpairs = [(tr.apply(x), tr.apply(y)) for x, y in pairs]
            expanded.append((f'{tid}@o{k}', vpairs, False, []))
    xs, ys, tidx, starts, bh, bw, val = ([], [], [], [0], [], [], [])
    out_ids = []
    for t, (tid, pairs, is_val, qs) in enumerate(expanded):
        out_ids.append(tid)
        if is_val:
            val.append((t, tid, qs))
        for x, y in pairs:
            xs.append(G.place(x))
            ys.append(G.place(y))
            tidx.append(t)
            bh.append(G.CANVAS - max(x.shape[0], y.shape[0]))
            bw.append(G.CANVAS - max(x.shape[1], y.shape[1]))
        starts.append(len(xs))
    corpus = Corpus(task_ids=tuple(out_ids), x=np.stack(xs).astype(np.int32), y=np.stack(ys).astype(np.int32), tidx=np.asarray(tidx, dtype=np.int32), starts=np.asarray(starts, dtype=np.int32), bound_h=np.asarray(bh, dtype=np.int32), bound_w=np.asarray(bw, dtype=np.int32))
    return (corpus, val)

def init_table(key, n_tasks: int, d_task: int):
    return jax.random.normal(key, (n_tasks, d_task)) * 0.1

def init_table_fields(key, n_tasks: int, n_fields: int, d_task: int):
    return jax.random.normal(key, (n_tasks, n_fields, d_task)) * 0.1

def precompute_labels(corpus: Corpus) -> jnp.ndarray:
    from recursive_reasoning.model import OBJ_ENC_MODES
    from recursive_reasoning.objects import connected_components

    @jax.jit
    def one(x):
        return jnp.stack([connected_components(x, m) for m in OBJ_ENC_MODES])
    return jax.lax.map(one, jnp.asarray(corpus.x))

def sample_batch(rng, corpus_dev: dict, n_tasks: int, batch: int):
    k_task, k_pair, k_oy, k_ox = jax.random.split(rng, 4)
    t_b = jax.random.randint(k_task, (batch,), 0, n_tasks)
    lo = corpus_dev['starts'][t_b]
    hi = corpus_dev['starts'][t_b + 1]
    u = jax.random.uniform(k_pair, (batch,))
    p_b = lo + jnp.floor(u * (hi - lo)).astype(jnp.int32)
    x_b = corpus_dev['x'][p_b]
    y_b = corpus_dev['y'][p_b]
    u_oy = jax.random.uniform(k_oy, (batch,))
    u_ox = jax.random.uniform(k_ox, (batch,))
    stride = int(corpus_dev.get('off_stride', 1))
    oy = jnp.floor(u_oy * (corpus_dev['bound_h'][p_b] // stride + 1)).astype(jnp.int32) * stride
    ox = jnp.floor(u_ox * (corpus_dev['bound_w'][p_b] // stride + 1)).astype(jnp.int32) * stride

    def roll(x, y, dy, dx):
        return (jnp.roll(x, (dy, dx), axis=(0, 1)), jnp.roll(y, (dy, dx), axis=(0, 1)))
    x_b, y_b = jax.vmap(roll)(x_b, y_b, oy, ox)
    labels_b = None
    if 'labels' in corpus_dev:
        lab = corpus_dev['labels'][p_b]
        labels_b = jax.vmap(lambda l, dy, dx: jnp.roll(l, (dy, dx), axis=(1, 2)))(lab, oy, ox)
    return (x_b, y_b, t_b, labels_b)

def build_y0_rows(k_a1, k_a2, k_a3, y_b, anchor_p: float, anchor_eps: float, ri_p: float=0.0, k_r1=None, k_r2=None):
    yp_b = None
    if anchor_p > 0:
        row = jax.random.bernoulli(k_a1, anchor_p, (y_b.shape[0], 1, 1))
        cell_m = jax.random.bernoulli(k_a2, anchor_eps, y_b.shape)
        rand = jax.random.randint(k_a3, y_b.shape, 0, 10)
        ycor = jnp.where(cell_m, rand, y_b)
        void = jnp.full_like(y_b, 10)
        yp_b = jnp.where(row, ycor, void)
    if ri_p > 0:
        row_ri = jax.random.bernoulli(k_r1, ri_p, (y_b.shape[0], 1, 1))
        rand_ri = jax.random.randint(k_r2, y_b.shape, 0, 10)
        base = yp_b if yp_b is not None else jnp.full_like(y_b, 10)
        yp_b = jnp.where(row_ri, rand_ri, base)
    return yp_b

def corpus_to_device(corpus: Corpus) -> dict:
    return {'x': jnp.asarray(corpus.x), 'y': jnp.asarray(corpus.y), 'starts': jnp.asarray(corpus.starts), 'bound_h': jnp.asarray(corpus.bound_h), 'bound_w': jnp.asarray(corpus.bound_w), 'off_stride': int(getattr(corpus, 'off_stride', 1))}

def save_ckpt(path, tree):
    import pickle
    host = jax.tree.map(lambda a: np.asarray(a) if isinstance(a, jax.Array) else a, tree)
    with open(path, 'wb') as f:
        pickle.dump(host, f)

def load_ckpt(path):
    if str(path).endswith('.npz'):
        from recursive_reasoning.checkpoints import load_weights
        return load_weights(path)
    import pickle
    with open(path, 'rb') as f:
        return pickle.load(f)
