#!/usr/bin/env python3
"""Recount compact prediction/cooperation/message evidence (NumPy only).

From the repository root: python reproduce/messages_and_cooperation.py --check
Reports are written only when --output PATH is supplied. No model inference,
training, network access, or original project paths are needed.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/messages_and_cooperation'
WIDTHS = (128, 192, 256)
ARMS = ('intact', 'edge_partners', 'edge_other_peers')


def load(name):
    with np.load(DATA / (name + '.npz'), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def interval(point, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(estimate=float(point), lo=float(lo), hi=float(hi))


def cluster_mean(x, pid, seed, draws=10000):
    """Observation weighting, whole-puzzle bootstrap; equal-puzzle sensitivity."""
    x = np.asarray(x, float).ravel()
    u, inv = np.unique(pid, return_inverse=True)
    sums = np.bincount(inv, weights=x)
    counts = np.bincount(inv).astype(float)
    per = sums / counts
    rng = np.random.default_rng(seed)
    obs, eq = np.empty(draws), np.empty(draws)
    for k in range(draws):
        ix = rng.integers(0, len(u), len(u))
        obs[k] = sums[ix].sum() / counts[ix].sum()
        eq[k] = per[ix].mean()
    return interval(sums.sum() / counts.sum(), obs), interval(per.mean(), eq)


def grouped_ratio(num, den, pid, transform=lambda x: x):
    """Remote-message reader: 5,000 whole-puzzle draws, seed 20261117."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    u = np.unique(pid)
    ns = np.array([num[pid == p].sum() for p in u])
    ds = np.array([den[pid == p].sum() for p in u])
    draws = np.random.default_rng(20261117).integers(0, len(u), (5000, len(u)))
    return interval(transform(ns.sum() / ds.sum()), transform(ns[draws].sum(1) / ds[draws].sum(1)))


def prediction(width, laws):
    d = load(f'prediction_{width}')
    s = d['var_state']; n = len(s)
    fraction = np.repeat(d['var_nedit'] / d['state_nwrong'][s].astype(float), 4)
    rows = {k: d['state_' + k][s].astype(float).ravel()
            for k in ('margin', 'commit', 'conflicts', 'wrong_peers')}
    rows.update(f=fraction, f2=fraction ** 2,
                nwrong=np.repeat(d['state_nwrong'][s].astype(float), 4),
                t=np.repeat(d['state_t'][s].astype(float), 4))
    target = d['state_sol'][s[:, None], d['state_E'][s]]
    y = (d['display'] == target).ravel().astype(float)
    pid = np.repeat(d['state_pid'][s], 4)
    dose = np.repeat(d['var_dose'], 4)
    def predict(law):
        x = np.stack([rows[k] for k in law['features']], 1)
        x = (x - np.asarray(law['mean'])) / np.asarray(law['sd'])
        coef = np.asarray(law['coef'])
        return 1 / (1 + np.exp(-np.clip(coef[0] + x @ coef[1:], -30, 30)))
    def loss(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    p, pb = predict(laws['L_p']), predict(laws['B_p'])
    gain, _ = cluster_mean(loss(pb) - loss(p), pid, [20261011, 25, width, 1], 2000)
    cal = {str(f): float(abs(y[dose == i].mean() - p[dose == i].mean()))
           for i, f in enumerate((0.1, 0.3, 0.5, 0.7, 0.9))}
    return dict(sampled=len(d['ids']), puzzles=len(np.unique(d['state_pid'])),
                states=len(d['state_pid']), observations=len(y), gain=gain,
                calibration=cal, calibrated_doses=sum(x <= .05 for x in cal.values()),
                worst_calibration_error=max(cal.values()))


def cooperation(width, second=False):
    d = load(f'cooperation_{width}' + ('_second' if second else ''))
    # Order: no edit, A, B, joint, argmax(score_A + score_B - score_0).
    correct = d['display'] == d['solution'][:, None, :]
    pid = np.repeat(d['state_pid'][d['panel'][:, 0]], 4)
    excess, eq = cluster_mean((correct[:, 3].astype(float) - correct[:, 4]).ravel(),
                              pid, [20261109, 3, width])
    levels = {k: float(correct[:, i].mean()) for i, k in
              enumerate(('noedit', 'A', 'B', 'joint', 'additive'))}
    levels['one'] = (levels['A'] + levels['B']) / 2
    return dict(sampled=len(d['ids']), puzzles=len(np.unique(pid)),
                states=len(d['state_pid']), observations=len(pid), levels=levels,
                excess=excess, equal_puzzle=eq)


def substitution():
    d = load('substitution_192'); target = d['solution']
    pid = np.repeat(d['meta'][:, 0], target.shape[1])
    correct = {k: (d[k] == target).ravel() for k in
               ('noedit', 'A', 'B', 'AB', 'replay', 'lin', 'rand', 'swap', 'linE', 'additive')}
    assert np.array_equal(correct['AB'], correct['replay'])
    net = {}; cond = {}
    for i, k in enumerate(('AB', 'replay', 'lin', 'rand', 'swap', 'linE')):
        net[k] = correct[k].astype(float) - correct['additive']
        ci, _ = cluster_mean(net[k], pid, [20261114, 3, i])
        cond[k] = dict(net=ci, help=float((correct[k] & ~correct['additive']).mean()),
                       harm=float((~correct[k] & correct['additive']).mean()))
    con = {}
    for i, (name, a, b) in enumerate((('P1_replay_minus_lin', 'replay', 'lin'),
            ('P2_rand_minus_lin', 'rand', 'lin'), ('P3_swap_minus_lin', 'swap', 'lin'),
            ('S1_replay_minus_linE', 'replay', 'linE'), ('S2_replay_minus_rand', 'replay', 'rand'),
            ('S3_replay_minus_swap', 'replay', 'swap'))):
        con[name], _ = cluster_mean(net[a] - net[b], pid, [20261114, 4, i])
    return dict(puzzles=len(np.unique(pid)), groups=len(d['meta']), observations=len(pid),
                resid_rel_median=float(np.median(d['resid_rel'])), conditions=cond, contrasts=con,
                levels={k: float(v.mean()) for k, v in correct.items()},
                share_removed=con['P1_replay_minus_lin']['estimate'] / cond['replay']['net']['estimate'])


def early_delay(width):
    d = load(f'early_delay_{width}'); initial = d['intact'][1]
    arms = {}; ever = {}
    for arm in ('intact', 'lag1', 'lag2', 'frozen', 'lag2_pulse', 'frozen_pulse'):
        ex = d[arm]; assert np.array_equal(ex[:2], d['intact'][:2])
        row = {'ever_exact_3_to_32': int(ex[2:].any(0).sum())}
        for h in (16, 32):
            row[f'exact_D{h}'] = int(ex[h-1].sum())
            row[f'new_completions_D{h}'] = int(ex[h-1, ~initial].sum())
            row[f'preserved_D{h}'] = int(ex[h-1, initial].sum())
        arms[arm] = row
        ever[arm] = {f'new_ever_by_D{h}': int(ex[2:h, ~initial].any(0).sum()) for h in (16, 32)}
    con = {}
    spec = (('lag1', 'intact', 16), ('lag2', 'intact', 16), ('lag2', 'frozen', 16),
            ('lag2_pulse', 'lag2', 16), ('frozen_pulse', 'frozen', 16),
            ('lag2_pulse', 'intact', 32), ('frozen_pulse', 'intact', 32),
            ('lag1', 'intact', 32), ('lag2', 'intact', 32))
    for i, (a, b, depth) in enumerate(spec, 1):
        # The original paired reader samples the archive's puzzle order directly.
        delta = d[a][depth-1].astype(float) - d[b][depth-1]
        rng = np.random.default_rng([20261110, width, i])
        bs = [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(10000)]
        con[f'{a}_minus_{b}_D{depth}'] = interval(delta.mean(), bs)
    return dict(n=len(d['ids']), solved_after_2=int(initial.sum()), arms=arms, new_ever=ever, contrasts=con)


def late_delay():
    d = load('late_delay_192')
    settled = (d['kind'] == 0) & d['prefix'][8:16].all(0)
    stalled = (d['kind'] == 1) & ~d['prefix'][15]
    arms = {}
    for k in ('intact', 'lag1', 'lag2', 'frozen16'):
        exact, distance = d[k][:, settled], d['distance_' + k][:, settled].astype(float)
        arms[k] = dict(settled_exact_at={str(h): float(exact[h-17].mean()) for h in (17, 20, 24, 32, 40, 48)},
                       settled_ever_lost=float((~exact.all(0)).mean()),
                       dist_settled_median={str(h): float(np.median(distance[h-17])) for h in range(17, 49)},
                       final_correct=int(exact[-1].sum()))
    return dict(settled=int(settled.sum()), stalled=int(stalled.sum()), arms=arms,
                first_lag1_loss=17 + int(np.flatnonzero((~d['lag1'][:, settled]).any(1))[0]),
                lag2_distance_increases_36_to_48=bool(np.all(d['distance_lag2'][31, settled] > d['distance_lag2'][19, settled])))


def replay(width):
    d = load(f'replay_{width}'); out = {}
    for t in (4, 6, 8):
        before = d['intact'][t-2]
        late = ~before & d['intact'][-1]
        ex = d[f'from_{t}']
        out[f'frozen_from_t{t}'] = dict(t0=t, before_exact=int(before.sum()), late=int(late.sum()),
                                     discovered=int((late & ex[-1]).sum()), lost=int((before & ~ex[-1]).sum()),
                                     exact16=int(ex[-1].sum()), intact16=int(d['intact'][-1].sum()),
                                     F=float((late & ex[-1]).sum() / late.sum()))
    return out


def conflicts(width):
    d = load(f'conflicts_{width}')
    pid = d['st_pid'][d['tg_state']]
    # All recorded target puzzles form the resampling population, even when a
    # particular class has no eligible target on a puzzle.
    u, inv = np.unique(pid, return_inverse=True)
    weights = np.random.default_rng([20261116, 13, width]).multinomial(
        len(u), np.full(len(u), 1 / len(u)), size=5000).astype(float)
    def sums(x):
        x = np.asarray(x, float)
        s = np.zeros(len(u)); np.add.at(s, inv, x)
        return s.sum(), weights @ s
    def ratio(x, n):
        sx, bx = sums(x); sn, bn = sums(n)
        return sx / sn, bx / bn
    correct = d['display'] == d['tg_e'][:, None]
    out = {}
    for label, c in (('V', 0), ('R', 3)):
        sel = d['tg_cls'] == c; arms = {}
        for i, name in enumerate(ARMS):
            eligible = sel & d['finite'][:, 0] & d['finite'][:, i]
            arms[name] = dict(n=int(eligible.sum()), correct=interval(*ratio(correct[:, i] * eligible, eligible)))
        paired = sel & d['finite'].all(1)
        pointq, bq = ratio(correct[:, 2] * paired, paired)
        pointp, bp = ratio(correct[:, 1] * paired, paired)
        out[label] = dict(n=int(sel.sum()), arms=arms, paired_n=int(paired.sum()), contrast=interval(pointq-pointp, bq-bp))
    return dict(puzzles=len(u), states=len(d['st_pid']), targets=len(pid), classes=out)


def messages(width):
    d = load(f'messages_{width}'); pid = d['meta'][:, 0]; response = {}
    for k in ('partner', 'other_peer'):
        # The frozen reader subtracts float32 archived scores before float64
        # inner products. Keeping this order reproduces its saved intervals.
        full = (d[k + '_full'] - d[k + '_clean']).astype(float)
        ins = (d[k + '_insert'] - d[k + '_clean']).astype(float)
        rem = (d[k + '_remove'] - d[k + '_clean']).astype(float)
        den = (full ** 2).sum(1)
        response[k] = dict(beta_insertion=grouped_ratio((ins * full).sum(1), den, pid),
                           lost_under_removal=grouped_ratio((rem * full).sum(1), den, pid, lambda x: 1-x))
    true, wrong = d['meta'][:, 2]-1, d['meta'][:, 3]-1
    ix = np.arange(len(pid))
    def margin(name):
        scores = d['target_' + name]
        return (scores[ix, true] - scores[ix, wrong]).astype(float)
    intact, start = margin('intact'), margin('start'); den = intact - start
    remote = {}
    for k in ('partners', 'other_peers_matched', 'non_peers_matched', 'all_other_cells'):
        remote[k] = dict(phi=grouped_ratio(intact-margin(k), den, pid),
                         repaired=float((d['target_' + k].argmax(-1) == true).mean()))
    return dict(puzzles=len(np.unique(pid)), states=len(pid), response=response, remote=remote,
                partners_minus_other_peers=grouped_ratio((intact-margin('partners')) - (intact-margin('other_peers_matched')), den, pid),
                margin_before_mean=float(start.mean()), margin_after_intact_mean=float(intact.mean()),
                repaired_intact=float((d['target_intact'].argmax(-1) == true).mean()))


def compare(actual, expected, prefix=''):
    """Check every saved reference quantity; computed output may contain more detail."""
    n = 0
    if isinstance(expected, dict):
        for key, value in expected.items():
            if key not in actual:
                raise AssertionError(f'Missing result: {prefix}.{key}')
            n += compare(actual[key], value, prefix + '.' + key)
    elif isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise AssertionError(f'Length mismatch: {prefix}')
        for i, (a, e) in enumerate(zip(actual, expected)):
            n += compare(a, e, prefix + f'[{i}]')
    elif isinstance(expected, (float, int)):
        if not np.isclose(actual, expected, rtol=0, atol=1e-10):
            raise AssertionError(f'{prefix}: recounted {actual!r}; archived {expected!r}')
        n = 1
    else:
        if actual != expected:
            raise AssertionError(f'{prefix}: {actual!r} != {expected!r}')
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare all archived reference quantities')
    parser.add_argument('--output', type=Path, help='optional JSON result path')
    args = parser.parse_args()
    if args.check and not __debug__:
        parser.error('--check requires assertions; run Python without -O or -OO')
    laws = json.loads((DATA / 'frozen_prediction.json').read_text())
    out = {}
    for width in WIDTHS:
        out[f'prediction_{width}'] = prediction(width, laws[str(width)])
        out[f'cooperation_{width}'] = cooperation(width)
        out[f'replay_{width}'] = replay(width)
        out[f'conflicts_{width}'] = conflicts(width)
        out[f'messages_{width}'] = messages(width)
    out['cooperation_192_second'] = cooperation(192, True)
    out['substitution_192'] = substitution()
    for width in (128, 192):
        out[f'early_delay_{width}'] = early_delay(width)
    out['late_delay_192'] = late_delay()
    if args.check:
        count = compare(out, json.loads((DATA / 'reference_results.json').read_text()))
        print(f'PASS: {count} archived quantities reproduced from {len(out)} compact evidence groups (absolute tolerance 1e-10).')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2) + '\n')
        print(args.output)
    if not args.check and not args.output:
        print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
