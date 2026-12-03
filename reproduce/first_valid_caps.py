#!/usr/bin/env python3
"""Recount Table 28: extending first-valid stopping from 16 to 64 iterations (Appendix A.12).

Run from the repository root: python reproduce/first_valid_caps.py --check
evidence/initialization_and_stopping/first_valid_caps.npz holds, for Attention 192 training
seeds 0, 1 and 2 (rows) and the 422,786 full-test puzzles in ascending test-ID order
(columns), the first iteration whose grid passes the validity check (1 to 64), or zero if
none of the 64 grids does. The seed-0 row must equal the first-valid record of the
benchmark checkpoint (first_valid_192.npz); training_runs checks every row against the
endpoint flags at both caps. NumPy only.
"""
if not __debug__:
    raise SystemExit('Run without -O or -OO: verification requires assertions.')

from pathlib import Path
import argparse
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/initialization_and_stopping'


def recount():
    with np.load(DATA / 'first_valid_caps.npz', allow_pickle=False) as record:
        first_valid = record['first_valid']
    assert first_valid.shape == (3, 422786) and first_valid.max() <= 64
    with np.load(DATA / 'first_valid_192.npz', allow_pickle=False) as record:
        seed0 = record['first_valid'].astype(int)  # zero-based, -1 when no grid is valid
    np.testing.assert_array_equal(np.where(seed0 < 0, 0, seed0 + 1), first_valid[0])
    rows = {}
    for seed, hits in enumerate(first_valid.astype(int)):
        times = np.where(hits == 0, 65, hits)
        unfinished = int(np.count_nonzero(times > 16))
        recovered = int(np.count_nonzero((times > 16) & (times <= 64)))
        mean16 = float(np.minimum(times, 16).mean())
        mean64 = float(np.minimum(times, 64).mean())
        rows[str(seed)] = {'unfinished_at_16': unfinished, 'solved_at_17_to_64': recovered,
                           'recovery_pct': 100 * recovered / unfinished,
                           'mean_iterations_cap_16': mean16, 'mean_iterations_cap_64': mean64,
                           'added_iterations': mean64 - mean16}
    return {'attention_192_seeds': rows}


def same(actual, expected, label):
    if isinstance(expected, dict):
        assert set(actual) == set(expected), label
        for key, value in expected.items():
            same(actual[key], value, f'{label}.{key}')
    elif isinstance(expected, float):
        assert abs(actual - expected) <= 1e-12 * max(1.0, abs(expected)), (label, actual, expected)
    else:
        assert actual == expected, (label, actual, expected)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true',
                    help='compare with evidence/initialization_and_stopping/first_valid_caps_reference.json')
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/first_valid_caps.json')
    args = ap.parse_args()
    result = recount()
    if args.check:
        same(result, json.loads((DATA / 'first_valid_caps_reference.json').read_text()), 'first_valid_caps')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('Seed  Unfinished at 16  Solved at 17-64  Recovery (%)  Mean at 16  Mean at 64  Added')
    for seed, row in result['attention_192_seeds'].items():
        print(f"{seed:>4}  {row['unfinished_at_16']:16d}  {row['solved_at_17_to_64']:15d}  "
              f"{row['recovery_pct']:12.2f}  {row['mean_iterations_cap_16']:10.3f}  "
              f"{row['mean_iterations_cap_64']:10.3f}  {row['added_iterations']:5.3f}")
    print('PASS: Table 28 recounted; the seed-0 row matches the benchmark first-valid record')


if __name__ == '__main__':
    main()
