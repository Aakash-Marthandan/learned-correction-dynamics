#!/usr/bin/env python3
"""Recount A.6's exploratory potential and update tests from compact observations.

Run: python reproduce/energy.py --check [--output outputs/energy.json]
NumPy and the standard library suffice. No model calls, raw score reconstruction,
or coefficient refitting. Included intervals are recomputed with the saved seeds.
"""
from pathlib import Path
import argparse
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/energy'
NAMES = ['two_state', 'two_state_dropout', 'one_state', 'one_state_dropout']
FEATURES = ['peer_collision', 'unit_balance', 'gini', 'entropy', 'clue_mismatch']
TOL = 1e-7
BOOT_SEED = 2026111307

def require(condition, message):
    if not condition:
        raise ValueError(message)

def mean_ci(values, offset):
    """Original 2,000-draw, puzzle-resampled descriptive 95% interval."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    require(len(values) > 0, 'Empty uncertainty population')
    rng = np.random.default_rng([BOOT_SEED, offset])
    draws = np.concatenate([values[rng.integers(0,len(values),(100,len(values)))].mean(1)
                            for _ in range(20)])
    return np.quantile(draws,[0.025,0.975]).tolist()

def candidates(features, fit):
    require(fit['features'] == FEATURES, 'Frozen feature order changed')
    scales, weights = np.asarray(fit['scales']), np.asarray(fit['weights'])
    require(scales.shape == weights.shape == (5,), 'Frozen fit shape')
    require(np.isfinite(scales).all() and (scales > 0).all(), 'Invalid scales')
    require(np.isfinite(weights).all() and (weights >= 0).all() and np.isclose(weights.sum(),1), 'Invalid weights')
    vals = {key:features[:,i] for i,key in enumerate(FEATURES)}
    vals['fixed_collision_gini_clue'] = features[:,0]+features[:,2]+features[:,4]
    vals['fixed_all_constraints_gini_clue'] = vals['fixed_collision_gini_clue']+features[:,1]
    vals['fitted_nonnegative_potential'] = (features/scales) @ weights
    return vals

def recount():
    meta = json.loads((DATA/'models_and_methods.json').read_text())
    require(meta['feature_order'] == FEATURES and meta['candidate_count'] == 8, 'Candidate scope changed')
    require(meta['tolerance'] == TOL, 'Rise tolerance changed')
    require([m['name'] for m in meta['models']] == NAMES, 'Model order changed')
    with np.load(DATA/'cohort.npz',allow_pickle=False) as z:
        require(set(z.files) == {'ids','split','group'}, 'Unexpected cohort arrays')
        ids,split,group = z['ids'],z['split'],z['group']
    require(ids.shape == split.shape == group.shape == (384,), 'Cohort shape')
    require(len(np.unique(ids)) == 384 and ((ids >= 0) & (ids < 422786)).all(), 'Cohort identities')
    require(np.array_equal(np.bincount(split),[192,96,96]), 'Fitting/confirmation split')
    require(np.array_equal(np.bincount(group),[128,256]), 'Cohort composition')
    require(np.array_equal(np.bincount(group[split==2]),[32,64]), 'Confirmation composition')
    out = {}
    for model in meta['models']:
        with np.load(DATA/f"{model['name']}.npz",allow_pickle=False) as z:
            require(set(z.files) == {'features','offsets','endpoints','exact_packed','mse','transition_offsets'}, 'Unexpected observation arrays')
            features,offsets,endpoints = z['features'],z['offsets'],z['endpoints']
            packed,mse,toff = z['exact_packed'],z['mse'],z['transition_offsets']
        require(packed.shape == (96,8) and packed.dtype == np.uint8, 'Exactness bit array')
        exact = np.unpackbits(packed,axis=1,count=64,bitorder='little').astype(bool)
        first = np.where(exact.any(1),exact.argmax(1),-1)
        lengths = np.where(first >= 0,first+1,64)
        expected_offsets = np.r_[0,lengths.cumsum()]
        expected_toff = np.r_[0,(lengths-1).cumsum()]
        require(np.array_equal(offsets,expected_offsets), 'Feature slices disagree with completion times')
        require(np.array_equal(toff,expected_toff), 'Transition slices disagree with completion times')
        require(features.shape == (offsets[-1],5) and features.dtype == np.float64, 'Feature observations')
        require(endpoints.shape == (96,5) and endpoints.dtype == np.float64, 'Endpoint observations')
        require(mse.shape == (toff[-1],2) and mse.dtype == np.float64, 'Prediction-error observations')
        require(np.isfinite(features).all() and np.isfinite(endpoints).all() and np.isfinite(mse).all(), 'Nonfinite observation')
        require((mse >= 0).all(), 'Negative squared error')
        for i in np.flatnonzero(lengths==64):
            require(np.array_equal(features[offsets[i+1]-1],endpoints[i]), 'Last recorded feature differs from endpoint')
        values = candidates(features,model['potential_fit'])
        ends = candidates(endpoints,model['potential_fit'])
        eligible = np.flatnonzero(lengths > 1)
        completing = np.flatnonzero(first > 0)
        require(len(eligible) and len(completing), 'No precompletion/completion observations')
        results = {}
        for index, (key, values_all) in enumerate(values.items()):
            starts = values_all[offsets[:-1]]
            endpoint_change = ends[key]-starts
            increments = [np.diff(values_all[offsets[i]:offsets[i+1]]) for i in eligible]
            rise_fractions = np.asarray([(d>TOL).mean() for d in increments])
            no_rises = np.asarray([not (d>TOL).any() for d in increments])
            final_changes = [values_all[offsets[i+1]-1]-values_all[offsets[i+1]-2] for i in completing]
            to_completion = [values_all[offsets[i+1]-1]-values_all[offsets[i]] for i in completing]
            require(abs(sum(to_completion)) > 1e-15, 'Undefined completion share')
            results[key] = {
                'mean_endpoint_change':float(endpoint_change.mean()),
                'end_below_start_fraction':float((endpoint_change < -TOL).mean()),
                'precompletion_increase_fraction':float(rise_fractions.mean()),
                'whole_precompletion_nonincreasing_fraction':float(no_rises.mean()),
                'maximum_precompletion_increase':float(max(d.max() for d in increments)),
                'any_rising_transition':bool((rise_fractions>0).any()),
                'completing_share_of_first_to_solution_change':float(sum(final_changes)/sum(to_completion)),
                'endpoint_mean_interval':mean_ci(endpoint_change,307+50*index),
            }
        # Retained per-transition errors permit paired puzzle-level aggregation;
        # raw probability tensors needed to reconstruct predictions are omitted.
        errors = np.asarray([mse[toff[i]:toff[i+1]].mean(0) for i in eligible])
        require((errors[:,0] > 1e-15).all(), 'Persistence denominator changed')
        relative = (errors[:,0]-errors[:,1])/errors[:,0]
        update = {'frozen_eta':float(model['constraint_update_fit']['eta']),
                  'persistence_mse':float(errors[:,0].mean()),
                  'constraint_mse':float(errors[:,1].mean()),
                  'fractional_mse_gain':float(relative.mean()),
                  'fractional_mse_gain_interval':mean_ci(relative,130)}
        out[model['name']] = {
            'confirmation_puzzles':96,'uniform_confirmation':32,'historical_failure_confirmation':64,
            'precompletion_eligible_puzzles':int(len(eligible)),
            'puzzles_completing_after_iteration_one':int(len(completing)),
            'all_eight_negative_mean_endpoint':all(v['mean_endpoint_change']<0 for v in results.values()),
            'all_eight_have_rises':all(v['any_rising_transition'] for v in results.values()),
            'potentials':results,'explicit_constraint_update':update}
    return out

def compare(actual, expected, name='root'):
    if isinstance(expected,dict):
        require(set(actual)==set(expected), f'{name}: keys differ')
        for k in expected: compare(actual[k],expected[k],name+'/'+k)
    elif isinstance(expected,list):
        require(len(actual)==len(expected), f'{name}: lengths differ')
        for i,value in enumerate(expected): compare(actual[i],value,name+'/'+str(i))
    elif isinstance(expected,bool):
        require(actual is expected,f'{name}: boolean differs')
    elif isinstance(expected,(int,float)):
        require(np.isclose(actual,expected,rtol=1e-9,atol=1e-12),f'{name}: {actual} != {expected}')
    else: require(actual==expected,f'{name}: values differ')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    result = recount()
    if args.check: compare(result,json.loads((DATA/'reference_results.json').read_text()))
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'pass':True,'models':len(result),'candidate_potentials':8,
                      'included_intervals_recomputed':True,
                      'all_models_negative_mean_endpoints_and_some_rises':all(
                          r['all_eight_negative_mean_endpoint'] and r['all_eight_have_rises'] for r in result.values()),
                      'update_fractional_mse_gain':{k:r['explicit_constraint_update']['fractional_mse_gain'] for k,r in result.items()}},indent=2))

if __name__=='__main__': main()
