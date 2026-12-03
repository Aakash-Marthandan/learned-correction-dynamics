from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'adapters' / 'arc'))  # shared adapter for the released models
import field_models_arc as FA

def select_tasks(m, name, seed):
    m._load_data()
    T = m._test
    gidx, pids = (T['group_indices'], T['puzzle_identifiers'])
    names = [m._ids[int(pids[int(gidx[g])])] for g in range(len(gidx) - 1)]
    if name == 'all':
        return names
    n = {'smoke5': 5, 'sub40': 40, 'sub100': 100}[name]
    return [names[g] for g in np.sort(np.random.default_rng(seed).choice(len(names), n, replace=False))]

def rollout(m, rows, D, init='fixed', std=1.0, gen=None, state=None):
    B = len(rows)
    batch = m.batch(rows)
    lab = m.labels(rows)
    gts = [r['gt'] for r in rows]
    st = state if state is not None else m.init_state(B, init, std, gen)
    prevH, prevL = (st[0].float(), st[1].float())
    ex, tex, tacc, qh, rH, rHr, rL = ([], [], [], [], [], [], [])
    for t in range(D):
        st, lg, q = m.step(st, batch)
        ex.append([m.exact(g, gt) for g, gt in zip(m.decode(lg), gts)])
        mask = lab != 0
        corr = (lg.argmax(-1) == lab) & mask
        tacc.append((corr.sum(-1).float() / mask.sum(-1).clamp_min(1)).tolist())
        tex.append((corr | ~mask).all(-1).tolist())
        qh.append(q.tolist())
        zH, zL = (st[0].float(), st[1].float())
        dH = zH - prevH
        rH.append(dH.abs().mean((1, 2)).tolist())
        rHr.append((dH.norm(dim=(1, 2)) / zH.norm(dim=(1, 2)).clamp_min(1e-12)).tolist())
        rL.append((zL - prevL).abs().mean((1, 2)).tolist())
        prevH, prevL = (zH, zL)
    T = lambda a: np.asarray(a).T.tolist()
    return (dict(exact=T(ex), token_exact=T(tex), token_acc=T(tacc), q=T(qh), rH=T(rH), rHr=T(rHr), rL=T(rL)), st)

def first_stable(seq):
    fe = next((i for i, v in enumerate(seq) if v), -1)
    return (fe, bool(fe >= 0 and all(seq[fe:])))

def auc(scores, labels):
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    if len(y) == 0 or y.all() or (~y).all():
        return None
    order = np.argsort(s, kind='mergesort')
    ss = s[order]
    r = np.empty(len(s))
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='trm_arc1')
    ap.add_argument('--mode', required=True, choices=['cold', 'draws', 'retain'])
    ap.add_argument('--set', default='all')
    ap.add_argument('--D', type=int, default=16)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--init', default='fixed')
    ap.add_argument('--std', type=float, default=1.0)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--device', default='mps')
    ap.add_argument('--dtype', default='fp32')
    ap.add_argument('--seed', type=int, default=20260905)
    ap.add_argument('--subset-seed', type=int, default=20260908)
    ap.add_argument('--L-cycles', type=int, default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--pid-zero', action='store_true', help='puzzle-identity control: the blank id 0 (all-zero embedding row) for every row and demo pair')
    ap.add_argument('--n-rows', type=int, default=None, help='fixed random subset of N canonical test inputs (rng(subset_seed), sorted) after task selection')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    if (out / 'done.json').exists():
        print('SKIP (done):', out)
        return
    t0 = time.time()
    dtype = {'fp32': torch.float32, 'bf16': torch.bfloat16}[a.dtype]
    m = FA.load(a.model, a.device, dtype, L_cycles=a.L_cycles)
    tasks = select_tasks(m, a.set, a.subset_seed)
    rows = m.dataset('test', canonical=True, tasks=tasks)
    if a.n_rows:
        rows = [rows[i] for i in np.sort(np.random.default_rng(a.subset_seed).choice(len(rows), a.n_rows, replace=False))]
    if a.limit:
        rows = rows[:a.limit]

    def prep(rs):
        if a.pid_zero:
            for r in rs:
                r['puzzle_identifier'] = 0
        return rs
    rows = prep(rows)
    if a.pid_zero:
        w = m.inner.puzzle_emb.weights if hasattr(m.inner.puzzle_emb, 'weights') else None
        assert w is not None and float(w[0].abs().max()) == 0.0, 'blank id 0 is expected to be the all-zero embedding row'
    n = len(rows)
    proto = dict(model=a.model, mode=a.mode, set=a.set, D=a.D, k=a.k, init=a.init, std=a.std, dtype=a.dtype, device=a.device, seed=a.seed, subset_seed=a.subset_seed, H_cycles=m.cfg['H_cycles'], L_cycles=m.cfg['L_cycles'], n_tasks=len(tasks), n=n, tasks=tasks if a.set != 'all' else 'all', pid_zero=bool(a.pid_zero), n_rows=a.n_rows, row_keys=[(r['task'], r['test_idx']) for r in rows] if a.n_rows else None)
    print('PROTO', json.dumps(proto), flush=True)
    recs = []

    def base(r):
        return dict(task=r['task'], test_idx=r['test_idx'], aug_id=r['aug_id'], puzzle_identifier=r['puzzle_identifier'], gt_shape=list(r['gt'].shape))
    if a.mode == 'cold':
        for b0 in range(0, n, a.batch):
            rb = rows[b0:b0 + a.batch]
            o, st = rollout(m, rb, a.D, a.init, a.std)
            for i, r in enumerate(rb):
                fe, stable = first_stable(o['exact'][i])
                recs.append(dict(**base(r), exact=o['exact'][i][-1], token_exact=o['token_exact'][i][-1], token_acc=o['token_acc'][i][-1], steps=a.D, first_exact=fe, exact_stable=stable, q_final=o['q'][i][-1], exact_by_step=o['exact'][i], token_exact_by_step=o['token_exact'][i], token_acc_by_step=o['token_acc'][i], q_halt_by_step=o['q'][i], resid_H_by_step=o['rH'][i], resid_H_rel_by_step=o['rHr'][i], resid_L_by_step=o['rL'][i]))
            if b0 // a.batch % 5 == 0 or b0 + len(rb) >= n:
                print(f"  {len(recs)}/{n}  exact@D so far {np.mean([x['exact'] for x in recs]):.4f}  ({time.time() - t0:.0f}s)", flush=True)
        E = np.array([x['exact_by_step'] for x in recs])
        Q = np.array([x['q_halt_by_step'] for x in recs])
        R = np.array([x['resid_H_by_step'] for x in recs])
        summ = dict(exact_acc=float(E[:, -1].mean()), n=n, exact_by_step=E.mean(0).tolist(), token_exact_acc=float(np.mean([x['token_exact'] for x in recs])), token_acc=float(np.mean([x['token_acc'] for x in recs])), q_halt_acc=float(np.mean((Q[:, -1] >= 0) == E[:, -1])), q_pos_frac=float((Q[:, -1] >= 0).mean()), ever_exact=float(E.any(1).mean()), exact_stable_frac=float(np.mean([x['exact_stable'] for x in recs])), first_exact_hist={str(k): int(v) for k, v in zip(*np.unique([x['first_exact'] for x in recs], return_counts=True))}, resid_H_by_step_mean=R.mean(0).tolist(), resid_H_final_solved=float(R[E[:, -1], -1].mean()) if E[:, -1].any() else None, resid_H_final_unsolved=float(R[~E[:, -1], -1].mean()) if (~E[:, -1]).any() else None, auc_neg_resid=auc(-R[:, -1], E[:, -1]), auc_neg_resid_rel=auc([-x['resid_H_rel_by_step'][-1] for x in recs], E[:, -1]), auc_q=auc(Q[:, -1], E[:, -1]), n_exact=int(E[:, -1].sum()), s_per_row_rollout=round((time.time() - t0) / max(n, 1), 3))
    elif a.mode == 'draws':
        K = a.k
        for b0 in range(0, n, a.batch):
            rb = rows[b0:b0 + a.batch]
            oc, _ = rollout(m, rb, a.D, 'fixed')
            per = [[] for _ in rb]
            for j in range(K):
                g = torch.Generator().manual_seed(a.seed * 1000 + b0 * 100 + j)
                o, _ = rollout(m, rb, a.D, 'random', a.std, g)
                for i in range(len(rb)):
                    per[i].append(dict(draw=j, exact=o['exact'][i][-1], token_exact=o['token_exact'][i][-1], token_acc=o['token_acc'][i][-1], resid_final=o['rH'][i][-1], resid_rel_final=o['rHr'][i][-1], q_final=o['q'][i][-1]))
            for i, r in enumerate(rb):
                ex = [d['exact'] for d in per[i]]
                recs.append(dict(**base(r), k=K, std=a.std, fixed_exact=oc['exact'][i][-1], fixed_resid_final=oc['rH'][i][-1], fixed_q_final=oc['q'][i][-1], n_exact_draws=int(sum(ex)), any_exact=bool(any(ex)), b1_exact=ex[0], draws=per[i]))
            print(f"  {len(recs)}/{n}  fixed {np.mean([x['fixed_exact'] for x in recs]):.4f}  draw-mean {np.mean([x['n_exact_draws'] / K for x in recs]):.4f}  ({time.time() - t0:.0f}s)", flush=True)
        summ = dict(n=n, k=K, std=a.std, fixed_exact=float(np.mean([x['fixed_exact'] for x in recs])), b1_exact=float(np.mean([x['b1_exact'] for x in recs])), mean_draw_exact=float(np.mean([x['n_exact_draws'] / K for x in recs])), any_of_k=float(np.mean([x['any_exact'] for x in recs])), fixed_solved_draw_rate=float(np.mean([x['n_exact_draws'] / K for x in recs if x['fixed_exact']])) if any((x['fixed_exact'] for x in recs)) else None, fixed_unsolved_draw_rate=float(np.mean([x['n_exact_draws'] / K for x in recs if not x['fixed_exact']])) if any((not x['fixed_exact'] for x in recs)) else None, draw_resid_mean=float(np.mean([d['resid_final'] for x in recs for d in x['draws']])), fixed_resid_mean=float(np.mean([x['fixed_resid_final'] for x in recs])), exact_by_draw=[float(np.mean([x['draws'][j]['exact'] for x in recs])) for j in range(K)], any_exact_given_fixed_unsolved=float(np.mean([x['any_exact'] for x in recs if not x['fixed_exact']])) if any((not x['fixed_exact'] for x in recs)) else None, n_fixed_unsolved_any_exact=int(sum((x['any_exact'] for x in recs if not x['fixed_exact']))), n_fixed_exact=int(sum((x['fixed_exact'] for x in recs))), n_any_exact=int(sum((x['any_exact'] for x in recs))), n_b1_exact=int(sum((x['b1_exact'] for x in recs))), all_draws_exact=float(np.mean([x['n_exact_draws'] == K for x in recs])), auc_neg_resid_draws=auc([-d['resid_final'] for x in recs for d in x['draws']], [d['exact'] for x in recs for d in x['draws']]), auc_neg_resid_rel_draws=auc([-d['resid_rel_final'] for x in recs for d in x['draws']], [d['exact'] for x in recs for d in x['draws']]), auc_q_draws=auc([d['q_final'] for x in recs for d in x['draws']], [d['exact'] for x in recs for d in x['draws']]), auc_neg_resid_fixed=auc([-x['fixed_resid_final'] for x in recs], [x['fixed_exact'] for x in recs]), auc_q_fixed=auc([x['fixed_q_final'] for x in recs], [x['fixed_exact'] for x in recs]), draw_resid_exact_mean=float(np.mean([d['resid_final'] for x in recs for d in x['draws'] if d['exact']])) if any((d['exact'] for x in recs for d in x['draws'])) else None, draw_resid_inexact_mean=float(np.mean([d['resid_final'] for x in recs for d in x['draws'] if not d['exact']])) if any((not d['exact'] for x in recs for d in x['draws'])) else None, s_per_row_rollout=round((time.time() - t0) / max(n * (K + 1), 1), 3))
    elif a.mode == 'retain':
        by_task = {}
        for r in rows:
            by_task.setdefault(r['task'], []).append(r)
        demo_rows_all = []
        for ti, (task, trs) in enumerate(by_task.items()):
            demos = prep(m.demos(task))
            od, sd_ = rollout(m, demos, a.D, 'fixed')
            carried = (sd_[0][-1:].expand(len(trs), -1, -1).clone(), sd_[1][-1:].expand(len(trs), -1, -1).clone())
            oc, _ = rollout(m, trs, a.D, 'fixed')
            ok, _ = rollout(m, trs, a.D, state=carried)
            for i, r in enumerate(trs):
                recs.append(dict(**base(r), n_demos=len(demos), demo_exact=[od['exact'][j][-1] for j in range(len(demos))], demo_token_acc=[od['token_acc'][j][-1] for j in range(len(demos))], demo_q_final=[od['q'][j][-1] for j in range(len(demos))], demo_first_exact=[first_stable(od['exact'][j])[0] for j in range(len(demos))], all_demos_exact=bool(all((od['exact'][j][-1] for j in range(len(demos))))), carried_from_demo=len(demos) - 1, cold_exact=oc['exact'][i][-1], carried_exact=ok['exact'][i][-1], cold_exact_by_step=oc['exact'][i], carried_exact_by_step=ok['exact'][i], cold_q_final=oc['q'][i][-1], carried_q_final=ok['q'][i][-1], carried_resid_H_by_step=ok['rH'][i], cold_resid_H_by_step=oc['rH'][i]))
            demo_rows_all.extend((od['exact'][j][-1] for j in range(len(demos))))
            if ti % 10 == 0 or ti == len(by_task) - 1:
                print(f"  task {ti + 1}/{len(by_task)}  demo-pair exact {np.mean(demo_rows_all):.4f}  test cold {np.mean([x['cold_exact'] for x in recs]):.4f}  carried {np.mean([x['carried_exact'] for x in recs]):.4f}  ({time.time() - t0:.0f}s)", flush=True)
        ce = np.array([x['cold_exact'] for x in recs])
        ke = np.array([x['carried_exact'] for x in recs])
        ade = np.array([x['all_demos_exact'] for x in recs])
        summ = dict(n=n, n_tasks=len(by_task), n_demo_pairs=len(demo_rows_all), demo_pair_exact=float(np.mean(demo_rows_all)), task_all_demos_exact=float(np.mean([x['all_demos_exact'] for x in recs])), test_cold_exact=float(ce.mean()), test_carried_exact=float(ke.mean()), carried_and_cold=float((ce & ke).mean()), carried_not_cold=float((ke & ~ce).mean()), cold_not_carried=float((ce & ~ke).mean()), test_cold_exact_given_all_demos=float(ce[ade].mean()) if ade.any() else None, test_cold_exact_given_not_all_demos=float(ce[~ade].mean()) if (~ade).any() else None)
    proto['wall_s'] = round(time.time() - t0, 1)
    with open(out / 'rows.jsonl', 'w') as f:
        for x in recs:
            f.write(json.dumps(x) + '\n')
    (out / 'summary.json').write_text(json.dumps(dict(proto=proto, summary=summ), indent=1))
    (out / 'done.json').write_text(json.dumps(proto))
    print('SUMMARY', json.dumps(summ)[:900])
    print(f"DONE {out} ({proto['wall_s']}s)")
if __name__ == '__main__':
    main()
