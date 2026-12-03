"""Prospective seed-1 eligibility pilot. Run with the repository's .venv/bin/python."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path[:0] = [str(ROOT / "tools/rebuttal_round1"), str(ROOT / "tools")]
from mf_engine import Engine
import rebuttal_p27
import t_engine


def signature(i, j):
    r, c = divmod(i, 9)
    s, t = divmod(j, 9)
    return (r == s, c == t, (r // 3, c // 3) == (s // 3, t // 3))


def count(puzzles, solutions, displays):
    counts = np.zeros((len(puzzles), 4, 4), dtype=int)
    unmatched = np.zeros(len(puzzles), dtype=int)
    for p, (puzzle, sol) in enumerate(zip(puzzles, solutions)):
        start, following = displays[:, 0, p], displays[:, 1, p]
        for i in np.flatnonzero(puzzle == 0):
            digit = int(start[0, i])
            if digit not in range(1, 10) or start[1, i] != digit:
                continue
            for j in np.flatnonzero(puzzle == 0):
                relation = signature(i, j)
                if i >= j or not any(relation) or not np.all(start[:, j] == digit):
                    continue
                if (sol[i] == digit) == (sol[j] == digit):
                    continue
                unmatched[p] += 1
                wrong, right = (i, j) if sol[j] == digit else (j, i)
                if not all(any(k != target and signature(target, k) == relation and
                               np.all(start[:, k] != digit) for k in np.flatnonzero(puzzle == 0))
                           for target in (wrong, right)):
                    continue
                outcome = (following[:, wrong] != digit).astype(int) + 2 * (following[:, right] != digit)
                counts[p, outcome[0], outcome[1]] += 1
    return unmatched, counts


def main():
    protocol = OUT / "PILOT_PROTOCOL.md"
    assert hashlib.sha256(protocol.read_bytes()).hexdigest() == (OUT / "pilot_protocol.sha256").read_text().split()[0]
    exclusions = set(map(int, rebuttal_p27.pool(192)))
    with np.load(ROOT / "runs/analysis/messages_w1_20261116/cohorts.npz", allow_pickle=False) as prev:
        for key in prev.files:
            exclusions.update(map(int, prev[key]))
    candidates = np.setdiff1d(np.arange(422786), np.fromiter(exclusions, dtype=int))
    ids = np.random.default_rng(20261201).choice(candidates, 64, replace=False)
    puzzles, sol = t_engine.load_puzzles(ids)
    puzzles, sol = puzzles.reshape(-1, 81), sol.reshape(-1, 81)
    model = Engine("S1@44000")
    assert model.sha == "45267905f1bd8ae246de403f3434c4408607a9fa09b4f03172a2e4cd8c63612f"
    gaussian = np.stack([model.EV.mi_z0(20261201, int(i), 1, model.z0.shape, 1.0, "gauss") for i in ids])
    displays = np.stack([model.run(puzzles, 2, z_start=start)["disp"] for start in (None, gaussian)])
    assert np.all((displays >= 1) & (displays <= 9))
    unmatched, counts = count(puzzles, sol, displays)
    np.savez_compressed(OUT / "pilot_records.npz", ids=ids, puzzles=puzzles, solutions=sol, displays=displays,
                        before_matching=unmatched, counts=counts)
    opposite = counts[:, 1, 2] + counts[:, 2, 1]
    matched = counts.sum((1, 2))
    summary = dict(model=model.meta, n=len(ids), exclusions=len(exclusions), raw_edges=int(unmatched.sum()),
                   raw_puzzles=int((unmatched > 0).sum()), matched_edges=int(matched.sum()),
                   matched_puzzles=int((matched > 0).sum()), opposing_edges=int(opposite.sum()),
                   opposing_puzzles=int((opposite > 0).sum()), threshold=8,
                   order=["neither", "wrong_only", "right_only", "both"], table_fixed_by_gaussian=counts.sum(0).tolist(),
                   protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
                   code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   records_sha256=hashlib.sha256((OUT / "pilot_records.npz").read_bytes()).hexdigest())
    (OUT / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
