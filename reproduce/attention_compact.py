"""Recount decoded attention evidence in the size-limited review supplement.

This does not repeat decoding of omitted logits or historical validation runs.
Every retained file is hash-checked; all primary scientific summaries, intervals,
follow-up diagnostics, timing and ranking are compared with the full archive.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import attention_full as A
import attention_full_followup as B
import attention_timing_ranking as C
import verify_release

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/attention'

def same(actual, expected, label):
    # JSON normalizes integer dictionary keys; no numerical tolerance is used.
    assert json.loads(json.dumps(actual, allow_nan=False)) == expected, label


def load(width, group, condition, inputs):
    arrays = {k: [] for k in ('pred', 'exact', 'error', 'empty_exact', 'rms', 'residual', 'first_hash')}
    paths = sorted((OUT / f'attention_{width}/{group}/{condition}').glob('batch_*.npz'))
    assert len(paths) == len(inputs['ids']) // 128
    for b, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as d:
            for key in ('ids', 'puz', 'sol'):
                assert np.array_equal(d[key], inputs[key][128*b:128*(b+1)]), (path, key)
            metadata = json.loads(str(d['metadata']))
            assert metadata['condition'] == condition and metadata['group'] == group
            assert metadata['source_manifest_sha256'] == A.sha(OUT / 'source_manifest.json')
            pr, puz, sol = d['pred'], d['puz'], d['sol']
            exact = (pr == sol[None]).all((2, 3))
            assert np.array_equal(exact, d['exact'])
            empty = puz == 0
            arrays['pred'].append(pr); arrays['exact'].append(exact)
            arrays['error'].append(((pr != sol[None]) & empty[None]).sum((2, 3))/empty.sum((1, 2))[None])
            arrays['empty_exact'].append(((pr == sol[None]) | ~empty[None]).all((2, 3)))
            for target, key in [('rms', 'carry_rms'), ('residual', 'carry_residual')]:
                assert np.isfinite(d[key]).all()
                arrays[target].append(d[key])
            if 'logits' in d.files:
                first_hash = hashlib.sha256(d['logits'][0].tobytes()).hexdigest()
            else:
                first_hash = str(d['first_logits_sha256'])
            arrays['first_hash'].append(first_hash)
            if group == 'repair' and condition != 'fixed':
                grid = inputs['sol'] if condition == 'answer' else inputs['eqr'] if condition == 'eqr' else inputs['random'][int(condition[-1])]
                assert np.array_equal(d['supplied_grid'], grid[128*b:128*(b+1)])
            if group == 'initialization' and condition == 'answer':
                assert np.array_equal(d['supplied_grid'], sol)
    return {k: v if k == 'first_hash' else np.concatenate(v, axis=1) for k, v in arrays.items()}


def main():
    verify_release.main([])
    primary = json.loads((OUT / 'analysis.json').read_text())
    follow = json.loads((OUT / 'followup_analysis.json').read_text())
    v4 = json.loads((OUT / 'v4_analysis.json').read_text())
    inputs = {}
    for group in ('repair', 'interventions', 'initialization'):
        with np.load(OUT / f'inputs/{group}.npz', allow_pickle=False) as d:
            inputs[group] = {k: d[k] for k in d.files}
    repair = inputs['repair']
    count = ((repair['eqr'] != repair['sol']) & (repair['puz'] == 0)).sum((1, 2))
    assert np.array_equal(count, repair['wrong_count'])
    assert np.all(((repair['random'] != repair['sol'][None]) & (repair['puz'][None] == 0)).sum((2, 3)) == count[None])
    for draw in range(4):
        reconstructed = repair['sol'].copy()
        for row, pid in enumerate(repair['ids']):
            rng = np.random.default_rng([20260917, int(pid), 77] if draw == 0 else [20260923, int(pid), 77, draw])
            empty = np.flatnonzero(repair['puz'][row].reshape(-1) == 0)
            chosen = empty[rng.choice(len(empty), int(count[row]), replace=False)] if count[row] else []
            for pos in chosen:
                reconstructed[row].reshape(-1)[pos] = (repair['sol'][row].reshape(-1)[pos]-1+int(rng.integers(1, 9))) % 9+1
        assert np.array_equal(reconstructed, repair['random'][draw])
    use = count > 0
    fraction = count / (repair['puz'] == 0).sum((1, 2)); hard = use & (fraction >= .5)
    same(dict(n=int(use.sum()), mean_initial_wrong_percent=100*float(fraction[use].mean())), follow['original_primary'], 'eligible population')
    same({name: B.clue_conflicts(grid[use], repair['puz'][use], repair['sol'][use])
          for name, grid in [('eqr', repair['eqr']), *[(f'random_{i}', g) for i, g in enumerate(repair['random'])]]},
         follow['exploratory']['source_clue_conflicts'], 'clue conflicts')
    assert int(hard.sum()) == follow['exploratory']['high_error_subgroup_n']
    chunks = predictions = 0
    common_ids = None
    for w in (128, 192, 256):
        expected = primary['models'][str(w)]
        rec = {c: load(w, 'interventions', c, inputs['interventions']) for c in ('intact', 'reset_fast', 'reset_slow', 'messages_off')}
        base = rec['intact']; initial = base['exact'][0]
        interventions = {}
        for c, r in rec.items():
            assert r['first_hash'] == base['first_hash']
            value = A.condition_summary(r)
            value.update(versus_intact=A.paired(r['exact'][-1], base['exact'][-1]),
                         interval=A.interval(r['exact'][-1].astype(float)-base['exact'][-1]),
                         initially_incorrect=A.events(r['exact'][:, ~initial]), initially_correct=A.events(r['exact'][:, initial]))
            interventions[c] = value
        same(interventions, expected['interventions'], f'{w} interventions')
        rr = {c: load(w, 'repair', c, repair) for c in ['fixed', 'answer', 'eqr', *[f'random_{i}' for i in range(4)]]}
        reference = rr['eqr']['exact'][-1, use]
        rep = dict(n_source=512, n_eligible=int(use.sum()), conditions={}, comparisons={})
        for c, r in rr.items():
            rep['conditions'][c] = A.condition_summary(r, use)
            rep['conditions'][c]['zero_error_cohort'] = A.condition_summary(r, ~use)
            rep['conditions'][c]['versus_ordinary'] = A.paired(r['exact'][-1, use], rr['fixed']['exact'][-1, use])
            if c.startswith('random_'):
                outcome = r['exact'][-1, use]
                rep['comparisons'][c] = dict(paired=A.paired(outcome, reference), interval=A.interval(outcome.astype(float)-reference, repair['rating_bin'][use]))
        averaged = np.stack([rr[f'random_{i}']['exact'][:, use] for i in range(4)]).mean(0)
        rep['four_draw_mean_vs_eqr'] = A.interval(averaged[-1]-reference, repair['rating_bin'][use])
        rep['answer_retention_all_512'] = A.events(rr['answer']['exact'])
        rep['ordinary_correction_before_completion'] = A.progress(rr['fixed']['pred'], repair['puz'], repair['sol'])
        same(rep, expected['repair'], f'{w} repair')
        ir = {c: load(w, 'initialization', c, inputs['initialization']) for c in ['fixed', 'answer', *[f'{f}_{j}' for j in range(4) for f in ('independent', 'shared')]]}
        initialization = {}
        for c, r in ir.items():
            value = A.condition_summary(r)
            value.update(versus_fixed=A.paired(r['exact'][-1], ir['fixed']['exact'][-1]), interval=A.interval(r['exact'][-1].astype(float)-ir['fixed']['exact'][-1]))
            initialization[c] = value
        same(initialization, expected['initialization'], f'{w} initialization')
        same(C.timing(rr['fixed']['pred'], repair['puz'], repair['sol']), v4['attention'][str(w)]['timing'], f'{w} timing')
        off = rec['messages_off']; whole, empty = off['exact'], off['empty_exact']
        scoring = dict(whole_correct=whole.sum(1).tolist(), empty_correct=empty.sum(1).tolist(),
                       differing_observations=[dict(iteration=int(t+1), test_id=int(inputs['interventions']['ids'][i])) for t, i in np.argwhere(whole != empty)],
                       empty_new_discoveries=int((empty[1:] & ~empty[0]).any(0).sum()))
        with np.load(ROOT / f'evidence/selection/attention_{w}_k128.npz', allow_pickle=False) as d:
            ex, score, ids = d['mi_exact_k'].astype(bool), d['mi_resid_k'], d['idx']
            assert np.isfinite(score).all() and np.array_equal(score, score.astype(np.float16).astype(score.dtype))
            assert np.array_equal(d['mi_true'], d['mi_verified'])
            if common_ids is None: common_ids = ids
            assert np.array_equal(common_ids, ids)
            rows = np.arange(len(ex)); a, b = score[:, :8].argmin(1), score.argmin(1)
            losses = rows[ex[rows, a] & ~ex[rows, b]]
            displacements = [dict(test_id=int(ids[i]), old_index=int(a[i]), new_index=int(b[i]), old_score=float(score[i, a[i]]), new_score=float(score[i, b[i]])) for i in losses]
            prefixes = {k: dict(covered=int(ex[:, :k].any(1).sum()), selected=int(ex[rows, score[:, :k].argmin(1)].sum())) for k in (1, 2, 4, 8, 16, 32, 64, 128)}
            same(prefixes, primary['existing'][str(w)]['selection']['prefixes'], f'{w} selection prefixes')
            same(A.paired(ex[rows, b], ex[rows, a]), primary['existing'][str(w)]['selection']['k8_to_k128'], f'{w} selection changes')
        follow_values = dict(first_update_random_mean_minus_eqr=A.interval(averaged[0]-rr['eqr']['exact'][0, use], repair['rating_bin'][use]),
            repair_correct_at_1_2_4_8_16={c: r['exact'][[0, 1, 3, 7, 15]][:, use].sum(1).tolist() for c, r in rr.items()},
            mean_first_update_error_percent={c: 100*float(r['error'][0, use].mean()) for c, r in rr.items()},
            message_scoring=scoring, selection_displacements_8_to_128=displacements,
            injected_answers_all_step_preservation=int(rr['answer']['exact'].all(0).sum()),
            exploratory=dict(high_error_endpoints={c: int(r['exact'][-1, hard].sum()) for c, r in rr.items()},
                             natural_first_grid_clue_conflicts=B.clue_conflicts(rr['fixed']['pred'][0], repair['puz'], repair['sol'])))
        for k, value in follow_values.items(): same(value, follow['models'][str(w)][k], f'{w} {k}')
        with np.load(OUT / f'validation_reference/SA{w}_selected.npz', allow_pickle=False) as d:
            trajectory = A.progress(d['preds'], d['puz'], d['sol'])
            for k, value in trajectory.items(): same(value, primary['existing'][str(w)]['trajectories'][k], f'{w} original trajectory {k}')
            with np.load(OUT / f'attention_{w}/validation.npz', allow_pickle=False) as new:
                assert np.array_equal(new['pred'], d['preds'])
        for r in [*rec.values(), *rr.values(), *ir.values()]:
            predictions += r['exact'].size; chunks += len(r['first_hash'])
    for model in ('C5', 'EQR', 'TRMPUB', 'SA256'):
        with np.load(ROOT / f'evidence/trajectories/B_{model}.npz', allow_pickle=False) as d:
            same(C.timing(d['preds'], d['puz'], d['sol']), v4['historical_timing'][model], f'{model} timing')
    for p in sorted((ROOT / 'evidence/selection').glob('*.npz')):
        same(C.ranking(p), v4['selection'][p.stem], f'{p.stem} ranking')
    assert (chunks, predictions) == (138, 282624)
    result = dict(status='verified', output_chunks=chunks, recounted_decoded_predictions=predictions,
                  corruption_draws_reconstructed=4, primary_models=[128,192,256],
                  scope='Saved decoded observations, residuals and scores; full-logit decoding and historical geometry/source execution checks are not repeated by this compact recount.')
    target = ROOT / 'outputs/attention/compact.json'
    target.parent.mkdir(parents=True, exist_ok=True); target.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))

if __name__ == '__main__': main()
