"""Recount the extended Sudoku controls (Appendix A.3) from released observations, without neural libraries.

Random grids are deterministic reconstructions of the archived construction,
not newly evaluated trajectories. Public-model rows are our historical ports.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'evidence/extended_controls'


def verify_inputs():
    manifest = json.loads((ROOT/'MANIFEST.json').read_text())['files']
    prefixes = ('evidence/extended_controls/', 'evidence/benchmark/', 'evidence/interventions/matched_repair.npz')
    for name, item in manifest.items():
        if name.startswith(prefixes):
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == item['sha256'], name


def matched_corruption(solution, empty, counts, ids):
    """Panel D RNG, including sequential per-cell draws; seed rule is preserved."""
    grids = solution.copy()
    for i, pid in enumerate(ids):
        rng = np.random.default_rng([20260917, int(pid), 77])
        cells = np.argwhere(empty[i])
        k = int(counts[i])
        picked = cells[rng.choice(len(cells), size=k, replace=False)] if k else np.zeros((0,2), int)
        for row, col in picked:
            grids[i,row,col] = (solution[i,row,col]-1+rng.integers(1,9)) % 9 + 1
    return grids


def conflict_counts(grid, puzzle, solution):
    """Pooled empty-cell counts. Given conflicts refute the tested digit itself."""
    grid, puzzle, solution = [x.reshape(-1,81) for x in (grid,puzzle,solution)]
    row, col = np.arange(81)//9, np.arange(81)%9
    box = row//3*3+col//3
    peers = ((row[:,None]==row)|(col[:,None]==col)|(box[:,None]==box)) & ~np.eye(81,dtype=bool)
    empty = puzzle==0
    wrong, right = (grid!=solution)&empty, (grid==solution)&empty
    general = ((grid[:,:,None]==grid[:,None,:])&peers[None]).any(2)
    given = ((grid[:,:,None]==puzzle[:,None,:])&peers[None]&(puzzle[:,None,:]!=0)).any(2)
    assert not (given&right).any()
    # A conflict-free wrong digit displaces its reference-solution peers.
    reference_peers = (solution[:,None,:]==grid[:,:,None])&peers[None]
    assert not (reference_peers & ~wrong[:,None,:] & (wrong&~general)[:,:,None]).any()
    output = {}
    for name, mask in [('wrong',wrong),('correct',right)]:
        n = int(mask.sum())
        output[name] = dict(n=n, any_conflict=int((mask&general).sum()),
                            given_conflict=int((mask&given).sum()),
                            any_conflict_percent=float(100*general[mask].mean()),
                            given_conflict_percent=float(100*given[mask].mean()))
    return output


def paired(a,b):
    assert a.shape == b.shape
    return dict(n=len(a), a_correct=int(a.sum()), b_correct=int(b.sum()),
                a_only=int((a&~b).sum()), b_only=int((b&~a).sum()),
                a_minus_b_pp=float(100*(a.astype(float)-b).mean()))


def aligned(path, ids):
    with np.load(path,allow_pickle=False) as z:
        saved = z['idx']
        assert len(np.unique(saved)) == len(saved)
        order = np.argsort(saved)
        positions = np.searchsorted(saved[order],ids)
        assert (positions<len(saved)).all()
        assert np.array_equal(saved[order][positions],ids)
        return z['cold_exact'][order[positions]].astype(bool)


def endpoint(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(n=len(z['idx']), correct=int(z['cold_exact'].sum()),
                    percent=float(100*z['cold_exact'].mean()))


def timestamp_rate(path, start, monitor_period):
    rows = json.loads(path.read_text())
    intervals = []
    for a,b in zip(rows,rows[1:]):
        # Exclude warmup, resumption/discontinuous steps, and intervals that
        # include scheduled monitor/checkpoint work after the preceding log.
        if a['step'] < start or b['step']-a['step'] != 50:
            continue
        if a['step'] % monitor_period == 0 or a['step'] % 5000 == 0:
            continue
        dt = (datetime.fromisoformat(b['time'])-datetime.fromisoformat(a['time'])).total_seconds()
        # Whole-second timestamps can coincide at high throughput. Keep those
        # steps in the aggregate; discarding dt=0 would halve the X5 estimate.
        if dt>=0:
            intervals.append(dt)
    return dict(intervals=len(intervals), optimizer_steps=50*len(intervals),
                seconds=sum(intervals), steps_per_second=50*len(intervals)/sum(intervals))


def reproduce():
    with np.load(DATA/'repair_context.npz') as context, np.load(ROOT/'evidence/interventions/matched_repair.npz') as old:
        ids = context['ids']; assert np.array_equal(ids,old['ids'])
        puzzle, solution, model = context['puzzle'],context['solution'],context['eqr_first_grid']
        empty = puzzle==0
        counts = ((model!=solution)&empty).sum((1,2))
        assert np.array_equal(counts,old['EQR_wrong_count'])
        random = matched_corruption(solution,empty,counts,ids)
        assert np.array_equal(((random!=solution)&empty).sum((1,2)),counts)
        assert np.array_equal(model[~empty],puzzle[~empty])
        use = counts>0
        repair = dict(n=int(use.sum()), construction=dict(numpy=np.__version__, seed=[20260917,'puzzle_id',77],
                     random_status='Reconstructed with the documented archived procedure; one evaluated draw per puzzle'),
                     conflict={name:conflict_counts(grid[use],puzzle[use],solution[use]) for name,grid in [('eqr',model),('random',random)]}, receivers={})
        for name in ['C5','EQR']:
            baseline=context[name+'_ordinary_ex16'][use]
            supplied=old[name+'_EQR_ex16'][use]; randomized=old[name+'_RAND_ex16'][use]
            repair['receivers'][name]=dict(ordinary_correct=int(baseline.sum()),
                supplied_correct=int(supplied.sum()), random_correct=int(randomized.sum()),
                supplied_vs_ordinary=paired(supplied,baseline), random_vs_ordinary=paired(randomized,baseline),
                ordinary_first_error_percent=float(100*context[name+'_ordinary_e1'][use].mean()))

    with np.load(ROOT/'evidence/benchmark/mlp_192_seed0_d64.npz') as z:
        ids=z['idx']; ours=z['cold_exact'].astype(bool)
    common={}
    for name in ['eqr','cgar','trmpub']:
        other=aligned(DATA/f'comparisons/{name}_d64.npz',ids)
        common[name]=paired(ours,other)
        common[name]['percent']=float(100*other.mean())
    x5={str(d):endpoint(DATA/f'comparisons/x5_d{d}.npz') for d in [16,64]}
    with np.load(DATA/'comparisons/x5_d64.npz') as z:
        subset=z['idx']
    x5['mlp_on_same_d64_subset']={str(seed):dict(correct=int(aligned(ROOT/f'evidence/benchmark/mlp_192_seed{seed}_d64.npz',subset).sum()), n=len(subset)) for seed in range(3)}
    config=json.loads((DATA/'comparisons/x5_config.json').read_text())
    x5['network_parameters']=config['n_params_bulk']
    x5['training_budget']=config['argv']['steps']
    rates={name:timestamp_rate(DATA/f'comparisons/{name}_training_times.json',50000 if name=='x5' else 2000,10000 if name=='x5' else 2000) for name in ['x5','mlp_seed1','mlp_seed2']}
    rates['x5_to_mlp_budget_time_ratio']={name:(960000/rates['x5']['steps_per_second'])/(50000/rates[name]['steps_per_second']) for name in ['mlp_seed1','mlp_seed2']}
    recipes={}
    reference_ids=None
    for name in ['reference','no_damping_noise','no_random_init_anchors','batch_lr']:
        recipes[name]={str(d):endpoint(DATA/f'recipes/{name}_d{d}.npz') for d in [16,64]}
        for d in [16,64]:
            with np.load(DATA/f'recipes/{name}_d{d}.npz') as z:
                if reference_ids is None: reference_ids=z['idx']
                assert np.array_equal(reference_ids,z['idx'])
    depth={}
    for width in [128,192,256]:
        with np.load(ROOT/f'evidence/benchmark/attention_{width}_d64.npz') as z:
            bits=np.unpackbits(z['exact_by_step'],axis=1,bitorder='little')[:,:64]
            depth[str(width)]={str(t):dict(n=len(bits),correct=int(bits[:,t-1].sum()),percent=float(100*bits[:,t-1].mean())) for t in [1,2,4,8,16,32,64]}
    return dict(repair=repair, common_evaluator_d64=common, x5=x5, training_timestamps=rates,
                recipe_fixed_start=recipes, attention_depth=depth,
                published=json.loads((DATA/'published_context.json').read_text()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'outputs/extended_controls.json')
    args=parser.parse_args()
    verify_inputs()
    result=reproduce()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(repair_n=result['repair']['n'], conflict=result['repair']['conflict'],
                         paired_models=list(result['common_evaluator_d64']), x5=result['x5'],
                         timing_ratio=result['training_timestamps']['x5_to_mlp_budget_time_ratio']),indent=2))


if __name__=='__main__':
    main()
