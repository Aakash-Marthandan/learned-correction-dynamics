"""Train/test equivalence audit under Sudoku's FULL symmetry group (digit relabeling x row/col perms within bands/stacks x band/stack perms x transpose).
Stage 1: a group-invariant signature for every puzzle; stage 2: an exact equivalence search on every train-test pair whose signatures collide."""
import numpy as np, itertools, sys, time
sys.path.insert(0, "<research-root>/src")
from qhrrn2 import sudoku_extreme as SX
d = SX.load_prepared("<research-root>/data/sudoku_extreme/sudoku_extreme_seed0_mon512.npz")
print({k: getattr(v, "shape", None) for k, v in d.items() if k != "meta"}); print(d["meta"])
P3 = list(itertools.permutations(range(3)))
LINE = np.array([[3 * b + r for b, rp in zip(bp, rps) for r in rp] for bp in P3 for rps in itertools.product(P3, repeat=3)])   # 1296 line arrangements
# sanity: band structure: each arrangement maps bands to bands
assert LINE.shape == (1296, 9) and all(len({x // 3 for x in row[i:i + 3]}) == 1 for row in LINE[:50] for i in (0, 3, 6))

def signature(q):
    """q (N, 9, 9) ints, 0 = empty. Returns an (N, k) int array invariant under the full group."""
    m = q != 0; N = len(q)
    rows = m.sum(2).reshape(N, 3, 3); cols = m.sum(1).reshape(N, 3, 3)
    def lines(x):   # sort within band, then sort bands lexicographically
        x = np.sort(x, 2); key = x[..., 0] * 100 + x[..., 1] * 10 + x[..., 2]; o = np.argsort(key, 1); return np.take_along_axis(x, o[..., None], 1).reshape(N, 9)
    r, c = lines(rows), lines(cols)
    swap = (r * (10 ** np.arange(9))[None]).sum(1) > (c * (10 ** np.arange(9))[None]).sum(1)      # transpose: unordered pair
    lo = np.where(swap[:, None], c, r); hi = np.where(swap[:, None], r, c)
    box = np.sort(m.reshape(N, 3, 3, 3, 3).sum((2, 4)).reshape(N, 9), 1)
    dig = np.sort(np.stack([(q == k).sum((1, 2)) for k in range(1, 10)], 1), 1)
    return np.concatenate([lo, hi, box, dig], 1)

def equivalent(A, B):
    """Exact search: is B = digit-relabel(position-transform(A))?"""
    mB = B != 0; rB = mB.sum(1); cB = mB.sum(0)
    for T in (A, A.T):
        mT = T != 0
        R = T[LINE]                                   # (1296, 9, 9) row arrangements
        keep = ((R != 0).sum(2) == rB[None]).all(1)
        for Ar in R[keep]:
            C = Ar[:, LINE].transpose(1, 0, 2)        # (1296, 9, 9) column arrangements
            mk = ((C != 0) == mB[None]).all((1, 2))
            for Ac in C[mk]:
                a, b = Ac[mB], B[mB]; mp = {}; inv = {}; ok = True
                for x, y in zip(a, b):
                    if mp.setdefault(x, y) != y or inv.setdefault(y, x) != x: ok = False; break
                if ok: return True
    return False

# selftest of the search: a random transform of a train puzzle must be found; a different puzzle must not
rng = np.random.default_rng(0); tr = d["train_q"].astype(np.int64); te = d["test_q"].astype(np.int64)
for i in range(20):
    A = tr[i]; perm = np.concatenate([[0], rng.permutation(9) + 1]); Bt = perm[A][LINE[rng.integers(1296)]][:, LINE[rng.integers(1296)]]
    if rng.random() < .5: Bt = Bt.T
    assert equivalent(A, Bt), i
    assert (signature(A[None]) == signature(Bt[None])).all(), i
assert not equivalent(tr[0], tr[1])
print("selftest OK: 20 random group elements recovered; signature invariant; a different puzzle rejected")

t0 = time.time(); sets = {"train (1,000)": tr, "test": te}
for k in d:
    if k.endswith("_q") and k not in ("train_q", "test_q"): sets[f"{k[:-2]} ({len(d[k])})"] = d[k].astype(np.int64)
sig = {k: signature(v) for k, v in sets.items()}; print(f"signatures in {time.time() - t0:.0f}s:", {k: v.shape for k, v in sig.items()})
def key(s): return [r.tobytes() for r in np.ascontiguousarray(s)]
te_index = {}
for j, kk in enumerate(key(sig["test"])): te_index.setdefault(kk, []).append(j)
for name in [n for n in sets if n != "test"]:
    pairs = [(i, j) for i, kk in enumerate(key(sig[name])) for j in te_index.get(kk, [])]
    t1 = time.time(); hits = [(i, j) for i, j in pairs if equivalent(sets[name][i], te[j])]
    print(f"{name} vs test: {len(pairs)} signature collisions -> {len(hits)} EQUIVALENT pairs ({time.time() - t1:.0f}s)", hits[:10])
# train vs the other held-out sets (the validation monitor must not be a disguised training puzzle either)
tr_index = {}
for i, kk in enumerate(key(sig["train (1,000)"])): tr_index.setdefault(kk, []).append(i)
for name in [n for n in sets if n not in ("test", "train (1,000)")]:
    pairs = [(i, j) for j, kk in enumerate(key(sig[name])) for i in tr_index.get(kk, [])]
    hits = [(i, j) for i, j in pairs if equivalent(tr[i], sets[name][j])]
    print(f"train vs {name}: {len(pairs)} signature collisions -> {len(hits)} EQUIVALENT pairs", hits[:10])
