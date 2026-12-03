"""Collect ordinary histories and preselect conflicts. No intervention outcomes are calculated."""
import hashlib
import json
from pathlib import Path

import numpy as np

import pilot
from pilot import Engine, OUT, ROOT, rebuttal_p27, t_engine


def check_protocol():
    assert hashlib.sha256((OUT / "CONFIRMATION_PROTOCOL.md").read_bytes()).hexdigest() == (OUT / "confirmation_protocol.sha256").read_text().split()[0]


def edge_options(displays, puzzle, sol):
    free = np.flatnonzero(puzzle == 0)
    start = displays[:, 0]
    following = displays[:, 1]
    options = []
    for ii, i in enumerate(free):
        d = int(start[0, i])
        if d not in range(1, 10) or start[1, i] != d:
            continue
        for j in free[ii + 1:]:
            sig = pilot.signature(i, j)
            if not any(sig) or not np.all(start[:, j] == d) or ((sol[i] == d) == (sol[j] == d)):
                continue
            w, r = (i, j) if sol[j] == d else (j, i)
            y = (following[:, w] != d).astype(int) - (following[:, r] != d).astype(int)
            if y[0] * y[1] != -1:
                continue
            matches = [np.array([k for k in free if k != t and pilot.signature(t, k) == sig and
                                 np.all(start[:, k] != d)], dtype=int) for t in (w, r)]
            if all(len(m) > 0 for m in matches):
                options.append((w, r, d, y, matches))
    return options


def main():
    check_protocol()
    excludes = set(map(int, rebuttal_p27.pool(192)))
    with np.load(ROOT / "runs/analysis/messages_w1_20261116/cohorts.npz") as old:
        for key in old.files:
            excludes.update(map(int, old[key]))
    with np.load(OUT / "pilot_records.npz") as calibration:
        excludes.update(map(int, calibration["ids"]))
    pool = np.setdiff1d(np.arange(422786), np.fromiter(excludes, int))
    ids = np.random.default_rng([20261201, 2]).choice(pool, 512, replace=False)
    puzzle, sol = t_engine.load_puzzles(ids)
    puzzle, sol = puzzle.reshape(-1, 81), sol.reshape(-1, 81)
    model = Engine("S1@44000")
    assert model.sha == "45267905f1bd8ae246de403f3434c4408607a9fa09b4f03172a2e4cd8c63612f"
    selected = {k: [] for k in ("index", "edge", "y", "alt", "states")}
    predictions = []
    for k in range(0, len(ids), 64):
        p = puzzle[k:k+64]
        gaussian = np.stack([model.EV.mi_z0(20261201, int(i), 1, model.z0.shape, 1.0, "gauss") for i in ids[k:k+64]])
        runs = [model.run(p, 2, start, keep_states=(1,)) for start in (None, gaussian)]
        batch = np.stack([run["disp"] for run in runs])
        predictions.append(batch)
        for b in range(len(p)):
            i = k + b
            choices = edge_options(batch[:, :, b], puzzle[i], sol[i])
            if not choices:
                continue
            seed = np.random.default_rng([20261201, 3, ids[i]])
            w, r, d, y, alternates = choices[int(seed.integers(len(choices)))]
            selected["index"].append(i)
            selected["edge"].append((w, r, d))
            selected["y"].append(y)
            selected["alt"].append([seed.choice(a) for a in alternates])
            selected["states"].append([run["states"][1][b] for run in runs])
        print("Screened", k + len(p), flush=True)
    pred = np.concatenate(predictions, axis=2)
    raw, counts = pilot.count(puzzle, sol, pred)
    ix = np.flatnonzero(counts[:, 1, 2] + counts[:, 2, 1])
    assert np.array_equal(ix, selected["index"])
    np.savez_compressed(OUT / "screen.npz", ids=ids, puzzles=puzzle, solutions=sol, predictions=pred, raw=raw, counts=counts,
                        **{k:v for k,v in selected.items() if k != "states"})
    np.save(OUT / "selected_carries.npy", np.asarray(selected["states"], dtype=np.float32))
    provenance = {k:t_engine.sha(OUT / k) for k in ("screen.py", "screen.npz", "selected_carries.npy", "CONFIRMATION_PROTOCOL.md")}
    (OUT / "screen_hashes.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("Completed ordinary history screen", len(ix), flush=True)


if __name__ == "__main__":
    main()
