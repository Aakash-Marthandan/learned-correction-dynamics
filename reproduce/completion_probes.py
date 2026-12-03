"""Recount the descriptive inner-cycle results from compact saved observations.

No inference, external data, or trained probe is needed. See docs/COMPLETION_PROBES.md.
"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/completion'
MODELS = ('mlp_192_seed0', 'attention_128', 'eqr')
UNITS = ([list(range(r * 9, r * 9 + 9)) for r in range(9)]
         + [[r * 9 + c for r in range(9)] for c in range(9)]
         + [[(3 * r + i) * 9 + 3 * c + j for i in range(3) for j in range(3)]
            for r in range(3) for c in range(3)])
PEERS = [set().union(*(set(u) for u in UNITS if c in u)) - {c} for c in range(81)]


def deduction_depth(seed, solution):
    """Parallel naked/hidden singles on an oracle-correct partial assignment."""
    known = seed.copy()
    depth = np.where(known != 0, 0, -1)
    round_index = 0
    while True:
        candidates = {c: set(range(1, 10)) - set(known[list(PEERS[c])])
                      for c in range(81) if known[c] == 0}
        assignments = {c: next(iter(v)) for c, v in candidates.items() if len(v) == 1}
        for unit in UNITS:
            for digit in set(range(1, 10)) - set(known[unit]):
                places = [c for c in unit if c in candidates and digit in candidates[c]]
                if len(places) == 1:
                    cell = places[0]
                    assert assignments.get(cell, digit) == digit
                    assignments[cell] = digit
        if not assignments:
            return depth
        round_index += 1
        for cell, digit in assignments.items():
            assert digit == solution[cell]
            known[cell], depth[cell] = digit, round_index


def average_ranks(values):
    values = np.asarray(values)
    return np.array([np.count_nonzero(values < v) + (np.count_nonzero(values == v) - 1) / 2
                     for v in values])


def summarize(path):
    with np.load(path, allow_pickle=False) as z:
        x, y = z['puz'].reshape(-1, 81), z['sol'].reshape(-1, 81)
        slow, shadow = z['slow_digit'], z['shadow_digit']
        margins = z['slow_margin'].astype(np.float64)
        metadata = json.loads(str(z['meta']))
    assert slow.shape == (48, 256, 81) and shadow.shape == (48, 6, 256, 81)
    assert metadata['H'] == 3 and metadata['L'] == 6
    empty = x == 0
    assert np.all(x[~empty] == y[~empty])
    exact = (slow == y[None]).all(-1)
    kappa = np.where(exact.any(0), exact.argmax(0) + 1, 0)
    cohort = np.flatnonzero((kappa >= 7) & exact[-1])
    wrong = (slow != y[None]) & empty[None]
    closures, first_shadow, correlations, lags = [], [], [], []
    previous_exact = wrong_total = depth_one = 0
    for i in cohort:
        a = kappa[i] - 1
        persistent = wrong[a-4:a, i].all(0)
        if persistent.any():
            before, after = np.median(margins[a-4, i, persistent]), np.median(margins[a-1, i, persistent])
            if before < 0:
                closures.append((after - before) / -before)
        correct = shadow[a, :, i] == y[i][None]
        assert np.array_equal(shadow[a, -1, i], slow[a, i])
        hits = np.flatnonzero(correct.all(-1))
        assert len(hits)
        first_shadow.append(int(hits[0] + 1))
        previous_exact += int((shadow[a-1, :, i] == y[i][None]).all(-1).any())
        stable = np.logical_and.accumulate(correct[::-1], axis=0)[::-1]
        time = np.where(stable.any(0), stable.argmax(0) + 1, 0)
        seed = np.where((~empty[i]) | (slow[a-1, i] == y[i]), y[i], 0)
        depth = deduction_depth(seed, y[i])
        cells = wrong[a-1, i] & (depth > 0) & (time > 0)
        wrong_total += int(wrong[a-1, i].sum())
        depth_one += int((wrong[a-1, i] & (depth == 1)).sum())
        if cells.sum() >= 5:
            dr, tr = average_ranks(depth[cells]), average_ranks(time[cells])
            if dr.std() > 0 and tr.std() > 0:
                correlations.append(float(np.corrcoef(dr, tr)[0, 1]))
        for j in range(a):
            seed = np.where((~empty[i]) | (slow[j, i] == y[i]), y[i], 0)
            if (deduction_depth(seed, y[i]) >= 0).all():
                lags.append(int(kappa[i] - (j + 1)))
                break
    assert len(lags) == len(cohort)
    assert np.array_equal(shadow[:, -1], slow)
    return dict(n=len(x), cohort=len(cohort), margin_closure=float(np.median(closures)),
                margin_closure_n=len(closures), first_exact_shadow_median=float(np.median(first_shadow)),
                previous_cycle_exact_shadow=previous_exact, median_oracle_seed_lag=float(np.median(lags)),
                median_order_rho=float(np.median(correlations)), order_eligible=len(correlations),
                wrong_cells=wrong_total, depth_one_cells=depth_one, exact_end=int(exact[-1].sum()),
                reference_exact_end=metadata['ref_exact_end'],
                early_cell_agreement=metadata['agree_iter1'],
                solved_agreement_through_four=metadata['agree_on_solved_through_4'],
                final_shadow_score_difference=metadata['same6'])


def main():
    expected = json.loads((DATA / 'summary.json').read_text())
    actual = {name: summarize(DATA / f'{name}.npz') for name in MODELS}
    for model in MODELS:
        assert actual[model].keys() == expected[model].keys()
        for key, value in actual[model].items():
            assert np.isclose(value, expected[model][key], rtol=1e-12, atol=1e-12), (model, key)
    output = ROOT / 'outputs'; output.mkdir(exist_ok=True)
    (output / 'completion_probes.json').write_text(json.dumps(actual, indent=2) + '\n')
    print(json.dumps({'status': 'verified', 'models': actual}, indent=2))


if __name__ == '__main__':
    main()
