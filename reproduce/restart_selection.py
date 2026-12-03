#!/usr/bin/env python3
"""Recount candidate selection in the nested TRM restart bank (Section 6, Appendix A.3.5).

Run from the repository root: python reproduce/restart_selection.py --check
Uses evidence/selection/trm_baseline.npz: our TRM, training seed 0 at 50,000 updates, 20,000
test puzzles, 128 Gaussian starts each run for 64 iterations. Reproduces the nested pools,
the paired 8-to-128-start comparison, the displaced returns, the worked example and three
retrospective checks: bounds over tied minima, the exact expectation over every 8-start
subset, and a lower bound for whole-grid plurality. NumPy and the standard library only.
"""
if not __debug__:
    raise SystemExit('Run without -O or -OO: verification requires assertions.')

from math import comb
from pathlib import Path
import argparse
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/selection'


def load_bank():
    with np.load(DATA / 'trm_baseline.npz', allow_pickle=False) as data:
        test_ids = data['idx']
        correct = data['mi_exact_k'].astype(bool)
        stored = data['mi_resid_k']
    # The residuals were rounded to float16 before storage as float64; every score
    # round-trips exactly, so float16 keeps all values and ties.
    residual = stored.astype(np.float16)
    np.testing.assert_array_equal(residual.astype(stored.dtype), stored)
    assert correct.shape == residual.shape == (20000, 128)
    return test_ids, correct, residual


def winning_subset_counts(correct, residual, subset_size):
    """Correct winners and total subsets, summed over puzzles, for every subset of a bank.

    The stable sort orders tied residuals by original draw index. Rank r (from 1) wins in
    comb(bank - r, subset - 1) of the subsets; Python integers keep the counts exact.
    """
    n, bank_size = correct.shape
    order = residual.argsort(axis=1, kind='stable')
    by_rank = np.take_along_axis(correct, order, axis=1).sum(axis=0)
    wins = sum(int(count) * comb(bank_size - rank, subset_size - 1)
               for rank, count in enumerate(by_rank, start=1))
    return wins, n * comb(bank_size, subset_size)


def recount():
    test_ids, correct, residual = load_bank()
    n = len(test_ids)
    rows = np.arange(n)
    pools, selections = {}, {}
    for k in (1, 2, 4, 8, 16, 32, 64, 128):
        covered = correct[:, :k].any(axis=1)
        winner = residual[:, :k].argmin(axis=1)  # the earliest draw wins a tie
        selected = correct[rows, winner]
        pools[str(k)] = {'covered': int(covered.sum()), 'selected': int(selected.sum()),
                         'uncovered': int(n - covered.sum()), 'missed': int((covered & ~selected).sum())}
        selections[k] = (covered, winner, selected)
    covered8, winner8, selected8 = selections[8]
    covered128, winner128, selected128 = selections[128]
    gained = ~selected8 & selected128
    lost = selected8 & ~selected128
    new_coverage = ~covered8 & covered128
    strict = (winner128 >= 8) & (residual[rows, winner128] < residual[rows, winner8])
    counts = correct.sum(axis=1)
    paired = {'wrong_returns_corrected': int(gained.sum()),
              'correct_returns_overturned': int(lost.sum()),
              'losses_to_a_new_strictly_lower_score': int((lost & strict).sum()),
              'solutions_newly_covered': int(new_coverage.sum()),
              'newly_covered_and_returned': int((new_coverage & selected128).sum()),
              'newly_covered_but_wrong_return': int((new_coverage & ~selected128).sum()),
              'gains_already_covered_at_8': int((covered8 & gained).sum()),
              'median_correct_among_128_on_losses': float(np.median(counts[lost])),
              'losses_with_correct_majority': int((lost & (counts > 64)).sum()),
              'losses_with_exactly_half_correct': int((lost & (counts == 64)).sum()),
              'losses_with_fewer_than_half_correct': int((lost & (counts < 64)).sum())}
    i = np.flatnonzero(lost)[np.argmin(test_ids[lost])]
    example = {'test_id': int(test_ids[i])}
    for k, winner in ((8, winner8[i]), (128, winner128[i])):
        example[str(k)] = {'correct_candidates': int(correct[i, :k].sum()),
                           'winning_draw': int(winner) + 1, 'winning_correct': bool(correct[i, winner]),
                           'winning_residual': float(residual[i, winner])}
    bounds = {}
    for k in (8, 128):
        scores, success = residual[:, :k], correct[:, :k]
        minima = scores == scores.min(axis=1, keepdims=True)
        bounds[str(k)] = {'lower': int((~(minima & ~success).any(axis=1)).sum()),
                          'upper': int((minima & success).any(axis=1).sum())}
    wins, total = winning_subset_counts(correct, residual, 8)
    strict_majorities = int((counts > 64).sum())
    checks = {'tied_minimum_bounds': bounds,
              'net_decline_8_to_128_at_least': bounds['8']['lower'] - bounds['128']['upper'],
              'uniform_8_subset_expected_accuracy_pct': 100 * wins / total,
              'uniform_8_subset_winning_counts': [wins, total],
              'full_bank_accuracy_pct': 100 * float(selected128.mean()),
              'plurality_returns_at_128_at_least': strict_majorities,
              'plurality_gain_over_residual_rule_at_least': strict_majorities - int(selected128.sum())}
    return {'puzzles': n, 'nested_pools': pools, 'paired_8_to_128': paired,
            'example_loss_with_lowest_test_id': example, 'retrospective_checks': checks}


def same(actual, expected, label):
    if isinstance(expected, dict):
        assert set(actual) == set(expected), label
        for key, value in expected.items():
            same(actual[key], value, f'{label}.{key}')
    elif isinstance(expected, list):
        assert len(actual) == len(expected), label
        for k, (a, e) in enumerate(zip(actual, expected)):
            same(a, e, f'{label}[{k}]')
    elif isinstance(expected, float):
        assert abs(actual - expected) <= 1e-12 * max(1.0, abs(expected)), (label, actual, expected)
    else:
        assert actual == expected, (label, actual, expected)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true',
                    help='compare with evidence/selection/restart_selection_reference.json')
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/restart_selection.json')
    args = ap.parse_args()
    result = recount()
    if args.check:
        same(result, json.loads((DATA / 'restart_selection_reference.json').read_text()), 'restart_selection')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    c = result['retrospective_checks']
    print(f"Tied minima: {c['tied_minimum_bounds']['8']} at 8 starts, {c['tied_minimum_bounds']['128']} at 128; "
          f"net decline at least {c['net_decline_8_to_128_at_least']}")
    print(f"Uniform 8-subset expectation {c['uniform_8_subset_expected_accuracy_pct']:.4f}% vs "
          f"{c['full_bank_accuracy_pct']:.4f}% for all 128; plurality at least "
          f"{c['plurality_returns_at_128_at_least']}")
    print('PASS: nested pools, paired comparison, example and retrospective checks recounted')


if __name__ == '__main__':
    main()
