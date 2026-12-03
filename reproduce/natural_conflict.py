#!/usr/bin/env python3
"""Recount the natural-conflict experiment (Section 4.2, Appendix A.7.1, Table 21).

Run from the repository root: python reproduce/natural_conflict.py --check
Reconstructs both cohorts, the selected conflicts, the prespecified contrasts with their
puzzle-bootstrap intervals and the descriptive accounting of which cell changed, from the
saved displays and endpoint digits in evidence/natural_conflict/. NumPy only; no inference.
"""
if not __debug__:
    raise SystemExit('Run without -O or -OO: verification requires assertions.')

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/natural_conflict'
UNIVERSE = np.arange(422786)
ROW, COL = np.divmod(np.arange(81), 9)
BOX = 3 * (ROW // 3) + COL // 3


def equal_groups(group):
    return group[:, None] == group[None, :]


RELATION = 4 * equal_groups(ROW) + 2 * equal_groups(COL) + equal_groups(BOX)
LEFT, RIGHT = np.where(np.triu(RELATION != 0, 1))
assert np.all((RELATION != 0).sum(axis=1) == 21)  # 20 peers plus the cell itself


def reconstruct_edges(data, pilot):
    """Eligible shared conflicts, their matched alternatives and the untreated choices."""
    displays = data['displays' if pilot else 'predictions']
    puzzles, solutions = data['puzzles'], data['solutions']
    n = len(puzzles)
    assert displays.shape == (2, 2, n, 81)
    assert np.all((1 <= displays) & (displays <= 9))
    assert np.all((puzzles == 0) | (puzzles == solutions))
    raw = np.zeros(n, int)
    table = np.zeros((n, 4, 4), int)
    selected = []
    for i in range(n):
        start, following = displays[:, 0, i], displays[:, 1, i]
        grid = start[0]
        shared = (puzzles[i] == 0) & (grid == start[1])
        correct = solutions[i] == grid
        edges = (shared[LEFT] & shared[RIGHT] & (grid[LEFT] == grid[RIGHT])
                 & (correct[LEFT] ^ correct[RIGHT]))
        raw[i] = edges.sum()
        opposing = []
        for a, b in zip(LEFT[edges], RIGHT[edges]):
            right, wrong = (a, b) if correct[a] else (b, a)
            digit = grid[a]
            candidates = (puzzles[i] == 0) & (start != digit).all(axis=0)
            signature = RELATION[a, b]
            options = [np.flatnonzero(candidates & (RELATION[cell] == signature))
                       for cell in (wrong, right)]
            if any(len(peers) == 0 for peers in options):
                continue
            wrong_leaves = following[:, wrong] != digit
            right_leaves = following[:, right] != digit
            code = wrong_leaves.astype(int) + 2 * right_leaves.astype(int)
            table[i, code[0], code[1]] += 1
            if sorted(code) == [1, 2]:
                y = wrong_leaves.astype(int) - right_leaves.astype(int)
                opposing.append(((wrong, right, digit), y, options))
        if opposing and not pilot:
            rng = np.random.default_rng([20261201, 3, int(data['ids'][i])])
            edge, natural, options = opposing[rng.integers(len(opposing))]
            alternatives = [rng.choice(peers) for peers in options]
            selected.append((i, edge, natural, alternatives))
    np.testing.assert_array_equal(raw, data['before_matching' if pilot else 'raw'])
    np.testing.assert_array_equal(table, data['counts'])
    if not pilot:
        for column, name in enumerate(('index', 'edge', 'y', 'alt')):
            np.testing.assert_array_equal([record[column] for record in selected], data[name])
    return {
        'raw_edges': int(raw.sum()), 'raw_puzzles': int((raw > 0).sum()),
        'matched_edges': int(table.sum()), 'matched_puzzles': int(table.any(axis=(1, 2)).sum()),
        'opposing_edges': int(table[:, 1, 2].sum() + table[:, 2, 1].sum()),
        'opposing_puzzles': int(((table[:, 1, 2] + table[:, 2, 1]) > 0).sum()),
        'table_fixed_by_gaussian': table.sum(axis=0).tolist(),
    }


def compare_outcomes(data, screen, summary):
    """Prespecified full-minus-random contrasts, signed toward the untreated donor's choice."""
    indexes = screen['index']
    for name, saved in (('pid', screen['ids'][indexes]), ('edge', screen['edge']),
                        ('alternatives', screen['alt']), ('native_y', screen['y'])):
        np.testing.assert_array_equal(data[name], saved)
    assert len(indexes) == len(set(data['pid']))
    answers = data['endpoint_digits']  # puzzle, direction, transplant, edge condition, endpoint
    assert answers.shape == (len(indexes), 2, 2, 3, 2)
    leaves = answers != data['edge'][:, 2, None, None, None, None]
    choice = leaves[..., 0].astype(int) - leaves[..., 1].astype(int)
    np.testing.assert_array_equal(choice, data['y'])
    # The untreated choices are opposite and nonzero, so the donor's own sign equals the
    # registered sign of the donor-minus-recipient comparison.
    native = screen['y']
    assert np.all(native[:, 0] * native[:, 1] == -1)
    donors = native[:, ::-1]
    full, rotation = choice[:, :, 0], choice[:, :, 1]
    per_puzzle = ((full - rotation) * donors[:, :, None]).mean(axis=1)
    columns = [per_puzzle[:, k] for k in range(3)]
    columns.append(columns[2] - columns[1])
    names = ('D_intact', 'D_conflict', 'D_other', 'D_other_minus_D_conflict')
    rng = np.random.default_rng([20261201, 5])
    indices = rng.choice(len(indexes), size=(10000, len(indexes)), replace=True)
    result = {}
    for name, values in zip(names, columns):
        mean = values.mean()
        ci = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
        np.testing.assert_allclose(mean, summary['results'][name]['estimate'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(ci, summary['results'][name]['ci'], rtol=0, atol=1e-12)
        result[name] = [float(mean), ci.tolist()]
    passed = all(result[name][1][0] > 0 for name in (names[0], names[2], names[3]))
    assert passed == summary['supports_pathway']
    return result


def describe_intact(data):
    """Post hoc accounting of which cell gave up the duplicated digit with intact attention."""
    intact = data['endpoint_digits'][:, :, :, 0, :]  # puzzle, direction, transplant, endpoint
    changed = intact != data['edge'][:, 2, None, None, None]
    donor = data['native_y'][:, ::-1, None]
    assert np.all(donor * data['native_y'][:, :, None] == -1)
    # Endpoints are initially wrong, then initially right. An untreated choice of +1 means
    # only the initially wrong cell changed.
    wrong, right = changed[..., 0], changed[..., 1]
    donor_changed = np.where(donor == 1, wrong, right)
    recipient_changed = np.where(donor == 1, right, wrong)
    arms = ('full_transfer', 'matched_random')
    table = {}
    for name, mask in (('donor_cell_only', donor_changed & ~recipient_changed),
                       ('recipient_cell_only', recipient_changed & ~donor_changed),
                       ('both', donor_changed & recipient_changed),
                       ('neither', ~donor_changed & ~recipient_changed)):
        table[name] = dict(zip(arms, map(int, mask.sum(axis=(0, 1)))))
    donor_total = dict(zip(arms, map(int, donor_changed.sum(axis=(0, 1)))))
    recipient_total = dict(zip(arms, map(int, recipient_changed.sum(axis=(0, 1)))))
    directions = int(donor_changed[..., 0].size)
    aligned = (donor_changed.astype(int) - recipient_changed.astype(int)).mean(axis=(0, 1))
    signed = ((donor_total['full_transfer'] - donor_total['matched_random'])
              - (recipient_total['full_transfer'] - recipient_total['matched_random'])) / directions
    return {'directions': directions, 'which_cell_changed': table,
            'donor_cell_changed': donor_total, 'recipient_cell_changed': recipient_total,
            'mean_donor_aligned_score': dict(zip(arms, map(float, aligned))),
            'signed_contrast': float(signed)}


def same(actual, expected, label):
    if isinstance(expected, dict):
        assert set(actual) == set(expected), label
        for key, value in expected.items():
            same(actual[key], value, f'{label}.{key}')
    elif isinstance(expected, list):
        assert len(actual) == len(expected), label
        for i, (a, e) in enumerate(zip(actual, expected)):
            same(a, e, f'{label}[{i}]')
    elif isinstance(expected, float):
        assert abs(actual - expected) <= 1e-12, (label, actual, expected)
    else:
        assert actual == expected, (label, actual, expected)


def recount():
    excluded = np.load(DATA / 'prior_excluded_ids.npy', allow_pickle=False)
    assert excluded.ndim == 1 and len(excluded) == len(set(excluded))
    pilot_summary = json.loads((DATA / 'pilot_summary.json').read_text())
    summary = json.loads((DATA / 'results.json').read_text())
    for protocol in ('pilot', 'confirmation'):
        expected = (DATA / f'{protocol}_protocol.sha256').read_text().split()[0]
        text = (DATA / f'{protocol.upper()}_PROTOCOL.md').read_bytes()
        assert hashlib.sha256(text).hexdigest() == expected, f'{protocol} protocol changed'
    with (np.load(DATA / 'pilot_records.npz', allow_pickle=False) as pilot,
          np.load(DATA / 'screen.npz', allow_pickle=False) as screen,
          np.load(DATA / 'intervention_records.npz', allow_pickle=False) as data):
        pool = np.setdiff1d(UNIVERSE, excluded)
        pids = np.random.default_rng(20261201).choice(pool, 64, replace=False)
        np.testing.assert_array_equal(pids, pilot['ids'])
        other = np.setdiff1d(pool, pids)
        ids = np.random.default_rng([20261201, 2]).choice(other, 512, replace=False)
        np.testing.assert_array_equal(ids, screen['ids'])
        pilot_count = reconstruct_edges(pilot, True)
        assert all(pilot_summary[k] == v for k, v in pilot_count.items())
        assert pilot_count['opposing_puzzles'] >= pilot_summary['threshold'] == 8
        screen_count = reconstruct_edges(screen, False)
        for actual, expected in ((summary['n_screened'], 512),
                                 (summary['n_raw'], screen_count['raw_puzzles']),
                                 (summary['n_match'], screen_count['matched_puzzles']),
                                 (summary['n_included'], screen_count['opposing_puzzles'])):
            assert actual == expected
        contrasts = compare_outcomes(data, screen, summary)
        intact = describe_intact(data)
        shared_keys = int(np.count_nonzero(screen['alt'][:, 0] == screen['alt'][:, 1]))
        example = int(screen['ids'][screen['index'][0]])
        selected = int(len(data['pid']))
    assert abs(intact['signed_contrast'] - contrasts['D_intact'][0]) <= 1e-12
    return {'pilot': pilot_count, 'confirmation': screen_count,
            'selected_puzzles': selected,
            'first_selected_puzzle_in_screening_order': example,
            'selected_conflicts_with_shared_alternative_key': shared_keys,
            'contrasts_with_95_percent_intervals': contrasts,
            'intact_attention_accounting': intact}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true',
                    help='also compare with evidence/natural_conflict/reference_results.json')
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/natural_conflict.json')
    args = ap.parse_args()
    result = recount()
    if args.check:
        same(result, json.loads((DATA / 'reference_results.json').read_text()), 'natural_conflict')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('PASS: cohorts, selected conflicts, Table 21 contrasts and intervals, and the '
          'intact-attention accounting reproduced from saved observations')


if __name__ == '__main__':
    main()
