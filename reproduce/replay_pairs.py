#!/usr/bin/env python3
"""Recount the paired message-replay outcomes in Section 4 (Attention 192, 256 puzzles).

Run from the repository root: python reproduce/replay_pairs.py --check
Pairs each puzzle's ordinary continuation with its replay of first-iteration messages
(evidence/structured_replay_controls/observations.npz) and counts which continuations reach
the solution at iteration 16. NumPy only.
"""
if not __debug__:
    raise SystemExit('Run without -O or -OO: verification requires assertions.')

from pathlib import Path
import argparse
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/structured_replay_controls'


def recount():
    with np.load(DATA / 'observations.npz', allow_pickle=False) as records:
        solution = records['messages_192__sol']
        ordinary = records['messages_192__intact']
        replay = records['messages_192__messages_frozen']
    np.testing.assert_array_equal(ordinary[0], replay[0])  # a shared first iteration
    initially_correct = np.all(ordinary[0] == solution, axis=(1, 2))
    ordinary_final = np.all(ordinary[-1] == solution, axis=(1, 2))
    replay_final = np.all(replay[-1] == solution, axis=(1, 2))
    wrong = ~initially_correct
    return {'puzzles': int(len(solution)),
            'initially_correct': int(initially_correct.sum()),
            'initially_correct_and_correct_at_both_endpoints':
                int((initially_correct & ordinary_final & replay_final).sum()),
            'initially_wrong': int(wrong.sum()),
            'initially_wrong_solved': {
                'neither': int((wrong & ~ordinary_final & ~replay_final).sum()),
                'replay_only': int((wrong & ~ordinary_final & replay_final).sum()),
                'ordinary_only': int((wrong & ordinary_final & ~replay_final).sum()),
                'both': int((wrong & ordinary_final & replay_final).sum())}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true',
                    help='compare with evidence/structured_replay_controls/replay_pairs_reference.json')
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/replay_pairs.json')
    args = ap.parse_args()
    result = recount()
    if args.check:
        expected = json.loads((DATA / 'replay_pairs_reference.json').read_text())
        assert result == expected, (result, expected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    pairs = result['initially_wrong_solved']
    print(f"{result['initially_wrong']} puzzles wrong after the shared first iteration: "
          f"both {pairs['both']}, ordinary only {pairs['ordinary_only']}, replay only "
          f"{pairs['replay_only']}, neither {pairs['neither']}")
    print('PASS: paired replay outcomes recounted')


if __name__ == '__main__':
    main()
