"""Recount saved observations admitted to full-account v4; never run a model.

Run from any directory with Python, NumPy and SciPy. --check compares with the
frozen JSON without writing. Completion timing/churn and ranking analyses were
specified retrospectively; the attention inference protocol predates its runs.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'evidence/attention'
OUTPUT = ROOT / 'outputs/attention/timing_ranking.json'
from attention_sources import source_path
SOURCES = {}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def register(path):
    SOURCES[str(path.relative_to(ROOT))] = digest(path)
    return path


def read_json(path):
    return json.loads(register(path).read_text())


def timing(pred, puzzle, solution):
    empty = puzzle == 0
    denom = empty.sum((1, 2))
    wrong = (pred != solution[None]) & empty[None]
    error = wrong.sum((2, 3)) / denom[None]
    exact = (pred == solution[None]).all((2, 3))
    tau = np.where(exact.any(0), exact.argmax(0) + 1, 0)
    cohort = np.flatnonzero(tau >= 3)
    records = []
    for i in cohort:
        t = tau[i] - 1  # zero-based first exact readout
        before = error[0, i] - error[t-1, i]
        penultimate = error[t-2, i] - error[t-1, i]
        early = error[0, i] - error[t-2, i]
        # Excludes both the penultimate and completing transitions.
        a, b = pred[:t-2, i], pred[1:t-1, i]
        wa, wb = wrong[:t-2, i], wrong[1:t-1, i]
        changed = ((a != b) & empty[i]).sum() / denom[i]
        repaired = (wa & ~wb).sum() / denom[i]
        broken = (~wa & wb).sum() / denom[i]
        assert np.isclose(early, repaired-broken)
        assert np.isclose(before, early+penultimate)
        records.append([before, penultimate, early, error[t-1, i], changed, repaired, broken])
    values = np.array(records) * 100
    names = ['before_completion_pp', 'penultimate_transition_pp', 'earlier_net_pp',
             'completing_transition_pp', 'earlier_digit_changes_per_100_empty_cells',
             'earlier_wrong_to_right_per_100_empty_cells', 'earlier_right_to_wrong_per_100_empty_cells']
    def aggregate(mask):
        v = values[mask]
        return dict(n=len(v), **dict(zip(names, v.mean(0).tolist()))) if len(v) else dict(n=0)
    result = dict(n=len(puzzle), depth=len(pred), first=int(exact[0].sum()), final=int(exact[-1].sum()),
                  cohort=aggregate(np.ones(len(cohort), dtype=bool)),
                  first_success_histogram={str(t): int((tau == t).sum()) for t in range(len(pred)+1)},
                  tau_at_least_4=aggregate(tau[cohort] >= 4), tau_at_least_9=aggregate(tau[cohort] >= 9),
                  improved=int((values[:, 0] > 1e-10).sum()), tied=int((abs(values[:, 0]) <= 1e-10).sum()),
                  worsened=int((values[:, 0] < -1e-10).sum()),
                  median_precompletion_error_percent=float(np.median(values[:, 3])), aligned=[])
    for lag in range(5):
        ids = cohort[tau[cohort] - lag >= 2]
        end = tau[ids] - lag - 1
        result['aligned'].append(dict(lag=lag, n=len(ids), mean_reduction_pp=float(
            100*(error[end-1, ids] - error[end, ids]).mean())))
    return result


def ranking(path):
    with np.load(register(path), allow_pickle=False) as data:
        ex, score, ids = data['mi_exact_k'].astype(bool), data['mi_resid_k'], data['idx']
    assert ex.shape == score.shape and np.isfinite(score).all()
    rows = np.arange(len(ex)); picked = score.argmin(1)
    mixed = np.flatnonzero(ex.any(1) & (~ex).any(1))
    auc = []
    for i in mixed:
        ranks = rankdata(-score[i], method='average')
        n = int(ex[i].sum())
        auc.append(float((ranks[ex[i]].sum()-n*(n+1)/2)/(n*(ex.shape[1]-n))))
    old = score[:, :8].argmin(1)
    losses = ex[rows, old] & ~ex[rows, picked]
    gains = ~ex[rows, old] & ex[rows, picked]
    assert (picked[losses] >= 8).all()
    assert (score[rows[losses], picked[losses]] < score[rows[losses], old[losses]]).all()
    correct = ex[losses].sum(1); k = ex.shape[1]
    return dict(n=len(ex), k=k, mixed_puzzles=len(mixed), mean_within_puzzle_auc=float(np.mean(auc)),
                median_within_puzzle_auc=float(np.median(auc)), uniform_choice_percent=float(ex.mean()*100),
                selected_percent=float(ex[rows, picked].mean()*100), coverage=int(ex.any(1).sum()),
                selected=int(ex[rows, picked].sum()), coverage_at_8=int(ex[:, :8].any(1).sum()),
                selected_at_8=int(ex[rows, old].sum()), gains_8_to_full=int(gains.sum()),
                losses_8_to_full=int(losses.sum()), lost_test_ids=ids[losses].tolist(),
                loss_correct_majority=int((2*correct > k).sum()), loss_exact_half=int((2*correct == k).sum()),
                loss_correct_minority=int((2*correct < k).sum()),
                loss_median_correct_candidates=float(np.median(correct)) if len(correct) else None)


def check_events(exact, record):
    ever = exact.any(0)
    assert exact.sum(1).tolist() == record['correct_by_step']
    assert int(ever.sum()) == record['ever']
    assert int((ever & ~exact[-1]).sum()) == record['terminal_loss']
    assert int((exact[:-1] & ~exact[1:]).any(0).sum()) == record['any_loss']
    assert int(exact.all(0).sum()) == record['retained_every_step']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    register(Path(__file__).resolve())
    primary = read_json(STUDY / 'analysis.json')
    followup = read_json(STUDY / 'followup_analysis.json')
    with np.load(register(STUDY / 'inputs/repair.npz')) as d:
        eligible = d['wrong_count'] > 0
    assert primary['status'] == 'complete'
    sources = read_json(STUDY / 'source_manifest.json')['sha256']
    outputs = read_json(STUDY / 'output_manifest.json')
    for name, sha in sources.items():
        assert digest(register(source_path(name))) == sha, name
    groups = {}; decoded = 0
    for name, sha in sorted(outputs.items()):
        path = register(STUDY / name)
        assert digest(path) == sha, name
        with np.load(path, allow_pickle=False) as d:
            pred = d['logits'].argmax(-1)
            pred = np.where(pred == 10, 0, pred)
            assert np.array_equal(pred, d['pred']), name
            ex = (pred == d['sol'][None]).all((2, 3))
            assert np.array_equal(ex, d['exact']), name
            decoded += ex.size
            groups.setdefault(str(Path(name).parent), []).append(
                {k: d[k] for k in ['pred', 'puz', 'sol', 'ids']})
    attention = {}
    for w in ['128', '192', '256']:
        key = f'attention_{w}/repair/fixed'
        d = {k: np.concatenate([x[k] for x in groups[key]], axis=1 if k == 'pred' else 0)
             for k in ['pred', 'puz', 'sol', 'ids']}
        model = primary['models'][w]
        interventions = {}
        for condition, rec in model['interventions'].items():
            actual = groups[f'attention_{w}/interventions/{condition}']
            ex = np.concatenate([(r['pred'] == r['sol'][None]).all((2, 3)) for r in actual], axis=1)
            check_events(ex, rec['events'])
            check_events(ex[:, ~ex[0]], rec['initially_incorrect'])
            check_events(ex[:, ex[0]], rec['initially_correct'])
            interventions[condition] = {key: rec[key] for key in
                ['events', 'versus_intact', 'interval', 'initially_incorrect', 'initially_correct']}
        for group, conditions in [('repair', model['repair']['conditions']), ('initialization', model['initialization'])]:
            for condition, rec in conditions.items():
                parts = groups[f'attention_{w}/{group}/{condition}']
                pred = np.concatenate([r['pred'] for r in parts], axis=1)
                sol = np.concatenate([r['sol'] for r in parts])
                puz = np.concatenate([r['puz'] for r in parts])
                ex = (pred == sol[None]).all((2, 3))
                error = ((pred != sol[None]) & (puz[None] == 0)).sum((2, 3)) / (puz == 0).sum((1, 2))[None]
                mask = eligible if group == 'repair' else np.ones(len(sol), dtype=bool)
                check_events(ex[:, mask], rec['events'])
                assert np.allclose(100*error[:, mask].mean(1), rec['mean_empty_error_percent'], atol=1e-10, rtol=0)
                if group == 'repair':
                    check_events(ex[:, ~mask], rec['zero_error_cohort']['events'])
        attention[w] = dict(timing=timing(d['pred'], d['puz'], d['sol']),
                            interventions=interventions, repair=model['repair'],
                            initialization=model['initialization'], geometry=model['geometry'])
    historical = {}
    for model in ['C5', 'EQR', 'TRMPUB', 'SA256']:
        with np.load(register(ROOT / f'evidence/trajectories/B_{model}.npz')) as d:
            historical[model] = timing(d['preds'], d['puz'], d['sol'])
    selection = {p.stem: ranking(p) for p in sorted((ROOT / 'evidence/selection').glob('*.npz'))}
    result = dict(version=4, scope='Saved-observation recount; no new training or inference. Timing decomposition, '
                  'revision-event counts and within-puzzle ranking are retrospective descriptive analyses.',
                  historical_timing=historical, attention=attention, selection=selection,
                  attention_followup=followup, verification=dict(decoded_predictions=decoded,
                  output_chunks=len(outputs), source_files=len(sources)), source_sha256=SOURCES)
    assert decoded == 282624 and len(outputs) == 138
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n'
    expected = json.loads((STUDY / 'v4_analysis.json').read_text())
    for key in result:
        if key != 'source_sha256':
            assert result[key] == expected[key], f'Saved scientific result differs: {key}'
    if not args.check:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(encoded)
    print(json.dumps(dict(status='verified' if args.check else 'written', output=str(OUTPUT),
                         decoded_predictions=decoded, output_chunks=len(outputs))))


if __name__ == '__main__':
    main()
