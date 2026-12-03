#!/usr/bin/env python3
"""Recount the width-128 cooperation follow-up at one to four iterations (Appendix A.9).

Run from the repository root: python reproduce/cooperation_followup.py --check
A registered study on a fresh Attention 128 cohort (1,024 sampled puzzles): joint corrections
of two disjoint cell sets versus the additive prediction from the separate edits, at untouched
wrong cells, k = 1 to 4 outer iterations after the edit. The primary horizon was k = 4.
Reads evidence/messages_and_cooperation/cooperation_128_followup.npz. NumPy only.
"""
if not __debug__:
    raise SystemExit('Run without -O or -OO: verification requires assertions.')

from pathlib import Path
import argparse
import json

import numpy as np

from messages_and_cooperation import cluster_mean, load

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/messages_and_cooperation'
ARMS = ('noedit', 'A', 'B', 'joint', 'additive')


def recount():
    d = load('cooperation_128_followup')
    # display: row (state, fraction, panel), horizon k = 1..4, arm, evaluation cell.
    # Arms: no edit, A, B, joint, argmax(score_A + score_B - score_noedit) in float64.
    assert d['display'].shape[1:] == (4, 5, 4)
    pid = np.repeat(d['state_pid'][d['panel'][:, 0]], 4)
    out = dict(sampled=len(d['ids']), puzzles=len(np.unique(pid)), states=len(d['state_pid']),
               observations=len(pid), horizons={})
    for k in range(1, 5):
        correct = d['display'][:, k - 1] == d['solution'][:, None, :]
        joint, additive = correct[:, 3], correct[:, 4]
        excess, equal_puzzle = cluster_mean((joint.astype(float) - additive).ravel(), pid,
                                            [20261110, 3, 128, k])
        out['horizons'][str(k)] = dict(
            levels={name: float(correct[:, i].mean()) for i, name in enumerate(ARMS)},
            excess=excess, equal_puzzle=equal_puzzle,
            help=float((joint & ~additive).mean()), harm=float((~joint & additive).mean()))
    return out


def same(actual, expected, label):
    if isinstance(expected, dict):
        assert set(actual) == set(expected), label
        for key, value in expected.items():
            same(actual[key], value, f'{label}.{key}')
    elif isinstance(expected, float):
        assert abs(actual - expected) <= 1e-10, (label, actual, expected)
    else:
        assert actual == expected, (label, actual, expected)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true',
                    help='compare with evidence/messages_and_cooperation/cooperation_128_followup_reference.json')
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/cooperation_followup.json')
    args = ap.parse_args()
    result = recount()
    if args.check:
        same(result, json.loads((DATA / 'cooperation_128_followup_reference.json').read_text()),
             'cooperation_followup')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    for k, row in result['horizons'].items():
        e, q = row['excess'], row['equal_puzzle']
        print(f"k = {k}: joint minus additive {100 * e['estimate']:+.2f} [{100 * e['lo']:+.2f}, "
              f"{100 * e['hi']:+.2f}] points (equal puzzle weights {100 * q['estimate']:+.2f} "
              f"[{100 * q['lo']:+.2f}, {100 * q['hi']:+.2f}]); no edit {100 * row['levels']['noedit']:.2f}%, "
              f"joint {100 * row['levels']['joint']:.2f}%, additive {100 * row['levels']['additive']:.2f}%")
    print(f"PASS: {result['puzzles']} eligible puzzles of {result['sampled']} sampled; all four horizons recounted")


if __name__ == '__main__':
    main()
