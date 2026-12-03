"""Recompute the central paper results from the included finite observations."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from recursive_reasoning.metrics import trajectory_counts, trajectory_events, candidate_prefixes, paired_outcomes


def reproduce():
    records = json.loads((ROOT/'evidence/records.json').read_text())
    models = json.loads((ROOT/'evidence/models.json').read_text())
    results = dict(benchmark={}, depth={}, selection={}, initialization={}, trajectories={}, state_reset={})
    for row in records:
        kind, name = row['kind'], row['name']
        with np.load(ROOT/row['path'], allow_pickle=False) as z:
            if kind in ('benchmark', 'depth'):
                ids, exact = z['idx'], z['cold_exact'].astype(bool)
                if len(np.unique(ids)) != len(ids):
                    raise ValueError(f'Duplicate puzzle IDs in {name}')
                r = dict(n=len(ids), correct=int(exact.sum()), percent=float(100*exact.mean()))
                if 'exact_by_step' in z.files:
                    bits = np.unpackbits(z['exact_by_step'], axis=1, bitorder='little')[:, :row['depth']].T.astype(bool)
                    if not np.array_equal(bits[-1], exact):
                        raise ValueError(f'Endpoint mismatch in {name}')
                    r['trajectory'] = trajectory_counts(bits)
                results[kind][name] = r
                if kind == 'benchmark':
                    expected = models[row['model']]['benchmark'][str(row['depth'])]
                    assert r['n'] == expected['n'] and r['correct'] == expected['correct'], name
            elif kind == 'selection':
                results[kind][name] = candidate_prefixes(z['mi_exact_k'], z['mi_resid_k'])
            elif kind == 'initialization':
                results[kind][name] = {k[:-3]: trajectory_counts(z[k]) for k in z.files if k.endswith('_ex')}
            elif kind == 'trajectories':
                exact = (z['preds'] == z['sol'][None]).all(axis=(2,3))
                error = ((z['preds'] != z['sol'][None]) & (z['puz'][None] == 0)).sum(axis=(2,3)) / np.maximum((z['puz']==0).sum(axis=(1,2)),1)[None]
                e = trajectory_events(exact)
                hit = e['first_step']; cohort = np.flatnonzero(hit >= 3)
                r = trajectory_counts(exact)
                r['completion_cohort_n'] = len(cohort)
                if len(cohort):
                    remaining = error[hit[cohort]-2, cohort]
                    r['median_error_before_completion_percent'] = float(100*np.median(remaining))
                    r['mean_earlier_correction_pp'] = float(100*np.mean(error[0,cohort]-remaining))
                results[kind][name] = r
            elif kind == 'state_reset':
                results[kind][name] = {k:paired_outcomes(z['exact'][-1],z[k]) for k in z.files if k.startswith('reset_carry_')}
    with np.load(ROOT/'evidence/interventions/matched_repair.npz') as z:
        eligible = z['EQR_wrong_count'] > 0
        assert np.array_equal(z['EQR_wrong_count'],z['RAND_wrong_count'])
        results['matched_repair'] = {receiver:paired_outcomes(z[receiver+'_EQR_ex16'][eligible],z[receiver+'_RAND_ex16'][eligible]) for receiver in ['C5','EQR']}
    with np.load(ROOT/'evidence/interventions/coupling_mlp.npz') as z:
        results['coupling_mlp'] = {condition:dict(
            outcomes=paired_outcomes(z['control__exact'][-1],z[condition+'__exact'][-1]),
            correct_by_step=z[condition+'__exact'].sum(axis=1).tolist(),
            mean_nll_by_step=z[condition+'__full__nll'].mean(axis=1).tolist())
            for condition in ['control','a05_all','a0_all','a0_first','a0_after']}
    with np.load(ROOT/'evidence/interventions/coupling_extension.npz') as z:
        results['coupling_extension'] = {name:paired_outcomes(z[name+'_control_exact'][-1],z[name+'_off_exact'][-1])
                                         for name in ['C5','C0','SA128']}
    with np.load(ROOT/'evidence/interventions/corpus_statistics.npz') as z:
        results['probability_progress'] = {k:z[k].mean(axis=1).tolist() for k in z.files
                                           if k.endswith(('__nll','__brier'))}
    rows = [json.loads(line) for line in (ROOT/'evidence/arc/cold.jsonl').read_text().splitlines()]
    assert len({(r['task'],r['test_idx']) for r in rows}) == len(rows)
    bits = np.array([r['exact_by_step'] for r in rows],bool).T
    results['arc'] = trajectory_counts(bits)
    results['arc']['task_count'] = len({r['task'] for r in rows})
    results['arc']['correct_at_both_endpoints'] = int((bits[0]&bits[-1]).sum())
    keys=[(r['task'],r['test_idx']) for r in rows]
    draw_rows={(r['task'],r['test_idx']):r for r in map(json.loads,(ROOT/'evidence/arc/restarts.jsonl').read_text().splitlines())}
    demo_rows={(r['task'],r['test_idx']):r for r in map(json.loads,(ROOT/'evidence/arc/demonstrations_and_transfer.jsonl').read_text().splitlines())}
    assert set(keys)==set(draw_rows)==set(demo_rows)
    draw_exact=np.array([[d['exact'] for d in draw_rows[k]['draws']] for k in keys],bool)
    scores=np.array([[d['resid_final'] for d in draw_rows[k]['draws']] for k in keys])
    results['arc']['restarts']=candidate_prefixes(draw_exact,scores,(1,2,4,8))
    fitted=np.array([demo_rows[k]['all_demos_exact'] for k in keys],bool)
    unique={k[0]:demo_rows[k] for k in keys}
    results['arc']['demonstrations']=dict(pairs=sum(v['n_demos'] for v in unique.values()),correct=sum(sum(v['demo_exact']) for v in unique.values()),all_fit_tasks=sum(v['all_demos_exact'] for v in unique.values()),all_fit_query_n=int(fitted.sum()),all_fit_query_correct=int(bits[-1,fitted].sum()),other_query_n=int((~fitted).sum()),other_query_correct=int(bits[-1,~fitted].sum()))
    results['arc']['demo_state_transfer']=paired_outcomes(bits[-1],np.array([demo_rows[k]['carried_exact'] for k in keys]))
    assert results['arc']['n']==419 and results['arc']['final']==128
    assert results['arc']['demonstrations']['pairs']==1363
    assert results['arc']['demonstrations']['correct']==1295
    assert results['arc']['demonstrations']['all_fit_query_correct']==121
    return results


def figures(results, out):
    os.environ.setdefault('MPLCONFIGDIR',str(out/'matplotlib-cache'))
    os.environ.setdefault('XDG_CACHE_HOME',str(out/'cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = json.loads((ROOT/'evidence/models.json').read_text())
    fig, axes = plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for name, m in models.items():
        y = results['benchmark'][name+'_d64']
        axes[0].scatter(m['parameters']/1e6,100-y['percent'],marker='o' if name.startswith('attention') else 's',
                        **({} if name.startswith('attention') else {'color':'gray'}))
        if name.startswith('attention'):
            right=name.endswith('256')
            axes[0].annotate(name.replace('_',' '),(m['parameters']/1e6,100-y['percent']),fontsize=7,
                            xytext=(-3 if right else 3,4),ha='right' if right else 'left',textcoords='offset points')
        if name.startswith('attention') and 'trajectory' in y:
            curve = np.array(y['trajectory']['correct_by_step'])/y['n']
            axes[1].plot(np.arange(1,len(curve)+1),100*(1-curve),label=name.replace('_',' '))
    axes[0].scatter([2],[1.78],marker='x',s=60,color='black',label='SE-RRM RoPE2D (reported protocol)')
    axes[0].scatter([],[],marker='s',color='gray',label='MLP 192: three training seeds')
    axes[0].set(xlabel='Parameters (millions)',ylabel='Incorrect puzzles at 64 iterations (%)',yscale='log')
    axes[1].set(xlabel='Outer iteration',ylabel='Incorrect puzzles (%)',yscale='log')
    for ax in axes: ax.legend(fontsize=7);ax.grid(alpha=.2)
    fig.savefig(out/'benchmark.png',dpi=180);fig.savefig(out/'benchmark.pdf');plt.close(fig)
    fig, axes=plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    groups=[['trm_baseline','trm_anchors','trm_random_init'],['attention_256_30k_reference','attention_256_30k_no_random_init_or_anchors']]
    for ax,names in zip(axes,groups):
        for name in names:
            row=results['selection'][name];ks=np.array([int(k) for k in row]);n=next(iter(row.values()))['n']
            line,=ax.plot(ks,[100*v['selected']/n for v in row.values()],label=name.replace('_',' '))
            ax.plot(ks,[100*v['covered']/n for v in row.values()],linestyle='--',color=line.get_color())
        ax.set(xscale='log',xlabel='Number of starts',ylabel='Correct puzzles (%)');ax.legend(fontsize=6);ax.grid(alpha=.2)
    fig.suptitle('Returned answers (solid) and candidate coverage (dashed)')
    fig.savefig(out/'selection.png',dpi=180);fig.savefig(out/'selection.pdf');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'outputs/main_results')
    p.add_argument('--figures',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    r=reproduce();(a.out/'results.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    if a.figures: figures(r,a.out)
    print(json.dumps(dict(benchmark={k:{a:b for a,b in v.items() if a!='trajectory'} for k,v in r['benchmark'].items()},matched_repair=r['matched_repair'],arc={k:v for k,v in r['arc'].items() if k not in ('correct_by_step','first_hit_histogram')}),indent=2))


if __name__=='__main__':main()
