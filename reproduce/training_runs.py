#!/usr/bin/env python3
"""Recount training replication, matched recurrence and common-grid evidence.

Run from the repository root: python reproduce/training_runs.py --check
NumPy and the standard library suffice. No model inference or external data.
"""
if not __debug__:
    raise SystemExit('Run without Python -O/-OO; checks require assertions.')

from pathlib import Path
import argparse
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/training_runs'
FIRST_VALID = ROOT / 'evidence/initialization_and_stopping/first_valid_caps.npz'
N_TEST, N_SUBSET, SUBSET_SEED = 422786, 50000, 20260822
BOOT_SEED, N_BOOT, CHUNK = 20261112, 20000, 250
NAMES = ['submitted_seed0', 'two_state_seed1', 'one_state_seed1',
         'two_state_dropout_seed1', 'one_state_dropout_seed1', 'two_state_seed2']


def unpack(a, n, axis=-1):
    return np.unpackbits(a, axis=axis, count=n, bitorder='little').astype(bool)


def percentile(x, level):
    alpha = (100.0 - level) / 2.0
    return np.percentile(x, [alpha, 100.0 - alpha]).tolist()


def bootstrap_columns(columns, family):
    """The registered multinomial puzzle bootstrap, preserving row order.

    All conditions are paired. This matches the original generator stream,
    draw count and chunking; it can take several minutes on a small machine.
    """
    columns = np.asarray(columns, dtype=np.float64)
    n = len(columns)
    rng = np.random.default_rng([BOOT_SEED, family])
    draws = np.empty((N_BOOT, columns.shape[1]))
    probabilities = np.full(n, 1.0 / n)
    for first in range(0, N_BOOT, CHUNK):
        k = min(CHUNK, N_BOOT - first)
        weights = rng.multinomial(n, probabilities, size=k).astype(np.float64)
        draws[first:first + k] = weights @ columns
    return draws / n


def contrast(columns, weights, draws, level):
    weights = np.asarray(weights, dtype=float)
    return {'estimate_pp': round(float(columns.mean(0) @ weights) * 100, 4),
            'interval_pp': [round(x, 4) for x in percentile(100 * draws @ weights, level)],
            'level': level}


def recount(first_valid_path):
    z = np.load(DATA / 'training.npz', allow_pickle=False)
    meta = json.loads((DATA / 'models_and_methods.json').read_text())
    ids = np.sort(np.random.default_rng(SUBSET_SEED).choice(N_TEST, N_SUBSET, replace=False))
    # Full-test rows are in canonical puzzle-ID order, not archive row order.
    full = unpack(z['full_exact_packed'], N_TEST)
    assert full.shape == (3, 2, N_TEST)
    if first_valid_path is not None:
        with np.load(first_valid_path, allow_pickle=False) as first:
            hits = first['first_valid']
        assert hits.shape == (3, N_TEST)
        assert np.all((hits >= 0) & (hits <= 64))
        for i, cap in enumerate((16, 64)):
            assert np.array_equal((hits > 0) & (hits <= cap), full[:, i])
    counts = full.sum(2)
    percent = counts * 100.0 / N_TEST
    out = {'full_test': {'puzzles': N_TEST, 'depths': [16, 64], 'seeds': [0, 1, 2],
                        'correct': counts.tolist(), 'accuracy_pct': percent.tolist(),
                        'mean_pct': percent.mean(0).tolist(),
                        'minimum_pct': percent.min(0).tolist(), 'maximum_pct': percent.max(0).tolist()}}
    # Six matched-subset records, including seed 2 for full/subset differences.
    sub = unpack(z['subset_exact_packed'], 64)
    assert sub.shape == (6, N_SUBSET, 64)
    out['factorial'] = {'puzzles': N_SUBSET, 'row_names': NAMES[:5],
                        'depths': [16, 64],
                        'first_iteration_correct': sub[:5, :, 0].sum(axis=1).tolist(),
                        'correct': sub[:5, :, [15, 63]].sum(1).tolist(),
                        'accuracy_pct': (sub[:5, :, :][:, :, [15, 63]].mean(1) * 100).tolist()}
    # Endpoint differences on the same puzzles at each outer iteration.
    # Use signed integers to preserve the initial one-state lead.
    totals = sub.sum(axis=1, dtype=np.int64)
    gaps = {}
    for name, two, one in [('no_dropout', 1, 2), ('dropout', 3, 4)]:
        difference = totals[two] - totals[one]
        positive = np.flatnonzero(difference > 0)
        first_lead = int(positive[0]) + 1 if positive.size else None
        gaps[name] = {
            'two_minus_one_pp': (100 * difference / N_SUBSET).tolist(),
            'first_two_state_lead_depth': first_lead,
            'lead_persists_to_64': first_lead is not None and bool(np.all(difference[first_lead - 1:] > 0)),
        }
    out['factorial']['depth_gaps'] = gaps
    # The manuscript's first factorial table uses the 50k execution only.
    columns = sub[[1, 2, 3, 4], :, 63].T.astype(float)
    boot = bootstrap_columns(columns, 1)
    adjusted = 100 * (1 - 0.05 / 3)
    out['factorial']['contrasts'] = {
        'two_minus_one_no_dropout': contrast(columns, [1, -1, 0, 0], boot, adjusted),
        'two_minus_one_dropout': contrast(columns, [0, 0, 1, -1], boot, adjusted),
        'interaction': contrast(columns, [1, -1, -1, 1], boot, 95.0),
        'interaction_adjusted': contrast(columns, [1, -1, -1, 1], boot, adjusted)}
    seed_columns = sub[[1, 0], :, 63].T.astype(float)
    out['factorial']['seed1_minus_submitted'] = contrast(seed_columns, [1, -1], bootstrap_columns(seed_columns, 7), 95.0)
    out['full_subset_discrepancies'] = {}
    for seed, row in [(1, 1), (2, 5)]:
        a = full[seed][:, ids].T
        b = sub[row][:, [15, 63]]
        out['full_subset_discrepancies'][str(seed)] = {
            'depths': [16, 64], 'disagreeing_puzzles': (a != b).sum(0).tolist(),
            'net_full_minus_subset_correct': (a.sum(0).astype(int) - b.sum(0)).tolist()}
    out['factorial']['temporary_or_terminal_losses'] = []
    out['factorial']['terminal_losses'] = []
    for bits in sub[1:5]:
        ever = np.maximum.accumulate(bits, axis=1)
        out['factorial']['temporary_or_terminal_losses'].append(int((ever & ~bits).any(1).sum()))
        out['factorial']['terminal_losses'].append(int((ever[:, -1] & ~bits[:, -1]).sum()))
    # Reconstruct the 567 shared accelerator failures and the frozen 256-panel.
    shared = ids[~sub[1:5, :, :8].any(2).any(0)]
    panel = np.random.default_rng([BOOT_SEED, 103]).permutation(shared)[:256]
    assert np.array_equal(panel, z['common_panel_ids'])
    panel_exact = unpack(z['common_panel_exact_packed'], 8)
    assert panel_exact.shape == (4, 256, 8)
    out['common_grid'] = {'shared_accelerator_failures': int(len(shared)), 'panel_puzzles': int(len(panel)), 'pairs': {}}
    for pair, model_rows, pidx in [('no_dropout', [0, 1], 1), ('dropout', [2, 3], 0)]:
        eligible = ~panel_exact[model_rows].any(2).any(0)
        eligible_ids = panel[eligible]
        assert np.array_equal(eligible_ids, z[pair + '_ids'])
        # Row order: Y(two,two), Y(one,two), Y(two,one), Y(one,one),
        # followed by the two native-state continuations. Each has 24 steps.
        exact = unpack(z[pair + '_exact_packed'], 24)
        assert exact.shape == (6, len(eligible_ids), 24)
        reached = exact.any(2).T.astype(float)
        n = len(reached)
        boot_ids = np.random.default_rng([BOOT_SEED, 311, pidx, 0]).integers(0, n, (N_BOOT, n))
        contrasts = {}
        for label, weights in [('receiver', [0.5, -0.5, 0.5, -0.5]),
                               ('source', [0.5, 0.5, -0.5, -0.5])]:
            d = (reached[:, :4] @ weights) * 100
            contrasts[label] = {'estimate_pp': float(d.mean()),
                                'interval_pp': percentile(d[boot_ids].mean(1), 98.75), 'level': 98.75}
        out['common_grid']['pairs'][pair] = {'puzzles': n, 'correct': reached.sum(0).astype(int).tolist(),
            'accuracy_pct': (reached.mean(0) * 100).tolist(), 'contrasts': contrasts}
    # Use non-EMA accuracy to break ties, then select the earliest checkpoint.
    out['selected_steps'] = {}
    for model in meta['models']:
        if 'validation_candidates' in model:
            rows = [r for r in model['validation_candidates'] if r['scheduled']]
            best = max(rows, key=lambda x: (x['ema_correct'], x['raw_correct'], -x['step']))
            assert best['step'] == model['selected_step']
            out['selected_steps'][model['name']] = best['step']
    return out


def compare(actual, expected, key='root'):
    """Check saved reference values; all displayed intervals are recomputed."""
    if isinstance(expected, dict):
        assert set(actual) == set(expected), key
        for k in expected: compare(actual[k], expected[k], key + '/' + k)
    elif isinstance(expected, list):
        assert len(actual) == len(expected), key
        for i, v in enumerate(expected): compare(actual[i], v, key + '/' + str(i))
    elif isinstance(expected, (float, int)):
        assert abs(float(actual) - expected) <= 1e-8, (key, actual, expected)
    else:
        assert actual == expected, (key, actual, expected)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true', help='Compare all results with the supplied reference output')
    ap.add_argument('--first-valid', type=Path, default=FIRST_VALID,
                    help='Compare first_valid_caps.npz with endpoint flags puzzle by puzzle')
    ap.add_argument('--output', type=Path, help='Optional JSON output path')
    args = ap.parse_args()
    result = recount(args.first_valid)
    if args.check:
        compare(result, json.loads((DATA / 'reference_results.json').read_text()))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    gaps = result['factorial']['depth_gaps']
    print(json.dumps({'pass': True, 'full_test_mean_pct': result['full_test']['mean_pct'],
                      'factorial_accuracy_pct': result['factorial']['accuracy_pct'],
                      'first_two_state_lead_depth': {k: v['first_two_state_lead_depth'] for k, v in gaps.items()},
                      'common_grid_puzzles': {k: v['puzzles'] for k, v in result['common_grid']['pairs'].items()},
                      'intervals_recomputed': True}, indent=2))
    print('Endpoint and first-valid success flags agree at both caps for every puzzle.')


if __name__ == '__main__':
    main()
