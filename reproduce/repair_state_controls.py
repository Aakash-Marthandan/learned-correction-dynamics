"""Recount clue-compatible repair and readout-preserving state controls.

Run from the package root. NumPy only; no inference or external archive required.
The compact file contains saved decoded grids and per-puzzle port summaries.
Numerical replay checks are reported as saved observations, not rerun here.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/repair_state_controls'


def paired_interval(a, b, strata):
    rng = np.random.default_rng(20260926)
    difference = np.asarray(a, float) - np.asarray(b, float)
    groups = [np.where(strata == value)[0] for value in np.unique(strata)]
    samples = np.empty(10000)
    for i in range(len(samples)):
        index = np.concatenate([g[rng.integers(len(g), size=len(g))] for g in groups])
        samples[i] = difference[index].mean()
    return (100 * np.percentile(samples, [2.5, 97.5])).tolist()


def main():
    reference = json.loads((DATA / 'reference.json').read_text())
    result = dict(repair={}, state={}, precision=reference['precision'])
    with np.load(DATA / 'observations.npz', allow_pickle=False) as z:
        sol, puz = z['input__sol'], z['input__puz']
        empty = puz == 0
        eligible = z['input__wrong_count'] > 0
        assert len(sol) == 512 and eligible.sum() == 438
        for family in ('legal_random', 'legal_at_eqr'):
            for draw in range(4):
                grid = z[f'input__{family}_{draw}']
                wrong = (grid != sol) & empty
                assert np.array_equal(wrong.sum((1, 2)), z['input__wrong_count'])
                assert np.array_equal(grid[~empty], puz[~empty])
                if family == 'legal_at_eqr':
                    assert np.array_equal(wrong, (z['input__eqr'] != sol) & empty)
                for b, i, j in np.argwhere(wrong):
                    digit, clues = grid[b, i, j], puz[b]
                    assert not ((clues[i] == digit).any() or (clues[:, j] == digit).any()
                                or (clues[i//3*3:i//3*3+3, j//3*3:j//3*3+3] == digit).any())

        def measures(pred):
            error = ((pred[0] != sol) & empty).sum((1, 2)) / empty.sum((1, 2))
            return float(error[eligible].mean() * 100), (pred[-1] == sol).all((1, 2))[eligible]

        for width in (128, 192, 256):
            early, exact = measures(z[f'repair_{width}__eqr'])
            row = dict(eqr=early, eqr_endpoint=int(exact.sum()))
            for family in ('uniform', 'legal_random', 'legal_at_eqr'):
                draws = [measures(z[f'repair_{width}__{family}_{j}']) for j in range(4)]
                row[family] = float(np.mean([d[0] for d in draws]))
                row[family + '_endpoint'] = float(np.mean([d[1].sum() for d in draws]))
                if family != 'uniform':
                    mean_exact = np.mean([d[1] for d in draws], axis=0)
                    row[family + '_delta'] = float(100 * (mean_exact - exact).mean())
                    row[family + '_ci'] = paired_interval(mean_exact, exact, z['input__rating_bin'][eligible])
            result['repair'][f'Attention {width}'] = row

            intact = z[f'state_{width}__intact']
            target = z[f'state_{width}__sol']
            first = (intact[0] == target).all((1, 2))
            final = (intact[-1] == target).all((1, 2))
            states = {}
            for mode in ('intact', 'reset_slow', 'reencode_slow', 'null_h0', 'null_random'):
                pred = z[f'state_{width}__{mode}']
                assert np.array_equal(pred[0], intact[0])
                last = (pred[-1] == target).all((1, 2))
                states[mode] = dict(final=int(last.sum()), lost=int((final & ~last).sum()),
                                    gained=int((~final & last).sum()), initially_correct=int(first.sum()),
                                    initially_correct_retained=int((first & last).sum()),
                                    initially_wrong_solved=int((~first & last).sum()))
            result['state'][str(width)] = states

        for receiver in ('MLP 192', 'EqR'):
            row = {}
            for family in ('eqr', 'uniform', 'legal_random', 'legal_at_eqr'):
                error = z[f'port_{receiver}__{family}_e1'][:, eligible]
                exact = z[f'port_{receiver}__{family}_ex16'][:, eligible]
                row[family] = float(error.mean() * 100)
                row[family + '_endpoint'] = float(exact.sum(axis=1).mean())
            result['repair'][receiver] = row

    def compare(a, b, path=''):
        if isinstance(b, dict):
            assert set(a) == set(b), path
            for key in b:
                compare(a[key], b[key], path + '/' + key)
        elif isinstance(b, (list, int, float)):
            assert np.allclose(a, b, rtol=1e-11, atol=1e-11), (path, a, b)
        else:
            assert a == b, path

    for key in ('repair', 'state'):
        compare(result[key], reference[key], key)
    for record in result['precision'].values():
        assert record['n'] == 16 and record['changed_argmax_cells'] == 0
        assert record['max_score_shift'] < 9e-5
    out = ROOT / 'outputs/repair_state_controls.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n')
    print('Repair, paired intervals and state-control recounts match; saved precision checks are bounded to 16 puzzles/model.')


if __name__ == '__main__':
    main()
