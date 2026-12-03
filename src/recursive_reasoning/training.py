"""Segmented Sudoku training, extracted from the experiment implementation.

The numerical update, RNG ordering, optimizer use, EMA and resume behavior
are preserved. Historical ARC branches are outside this release's scope.
"""
import dataclasses, functools, json, math, sys, time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax
from recursive_reasoning import episodic as E, grid as G, sudoku_extreme as SX
from recursive_reasoning import trm_cell as TC, dec_cell as DC
from recursive_reasoning.objective import log_stablemax
from recursive_reasoning.config import config_record
MON_CHUNK = 128


def drop_kw(cfg, key):
    """Dropout stream for the training forward of a recipe with dec_dropout > 0; {} otherwise."""
    return {'drop_rng': jax.random.fold_in(key, 0xD0D0)} if getattr(cfg, 'dec_dropout', 0.0) > 0 else {}
def sudoku_monitor(state, cfg, val_pairs, *, t_cold=64, t_ret=8, n_lam=16, lam_iters=12):
    from recursive_reasoning import evaluation as EV
    from recursive_reasoning import model as M
    params = state['model']
    tvj = jnp.asarray(state['table'][0])
    layout = getattr(cfg, 'sudoku_layout', 'origin') or 'origin'
    eta, eta_z = (float(v) for v in M.eq_etas(params, cfg))
    ab = EV.coupled_ab(params, cfg)
    if cfg.cell_kind in ('trm', 'dec'):
        t_cold = cfg.T
    puz9 = np.stack([np.asarray(p_, np.int32) for p_, _ in val_pairs])
    sol9 = np.stack([np.asarray(s_, np.int32) for _, s_ in val_pairs])
    x_can = EV.place_batch(puz9, layout)
    B = x_can.shape[0]
    from recursive_reasoning import sudoku as SUD
    cv = SUD.layout_canvas(layout)
    void = jax.nn.one_hot(jnp.full((cv, cv), G.VOID, jnp.int32), M.VOCAB).transpose(2, 0, 1)
    y0v = jnp.broadcast_to(void, (B,) + void.shape)
    ex_last = []
    for i0 in range(0, B, MON_CHUNK):
        ex, _, _, _ = EV.run_batch(params, cfg, tvj, x_can[i0:i0 + MON_CHUNK], y0v[i0:i0 + MON_CHUNK], t_total=t_cold, tau=1.0, gamma=1.0, sol9=sol9[i0:i0 + MON_CHUNK], puz9=puz9[i0:i0 + MON_CHUNK], eta=eta, eta_z=eta_z, layout=layout, ab=ab)
        ex_last.append(np.asarray(ex[-1]))
    val_cold = float(np.concatenate(ex_last).mean())
    if cfg.cell_kind in ('trm', 'dec'):
        return {f'val_t{t_cold}': val_cold, 'eta': eta, 'eta_z': eta_z, 'n_val': int(B)}

def nan_abort(out: Path, step: int, metrics_f):
    (out / 'NAN_ABORT.txt').write_text(f'Non-finite loss at step {step}; training stopped.\n')
    metrics_f.close()
    print(f'Non-finite loss at step {step}: stopping; inspect the last finite checkpoint before resuming.', flush=True)
    sys.exit(3)

def field_fpa_loss(TCm, p, cfg, x, y, key, hw, codes=None):
    B, H, W = x.shape
    nf = max(1, int(round(B * cfg.fpa_frac)))
    k_e, k_m, k_c, k_n = jax.random.split(key, 4)
    xs, ys = (x[:nf], y[:nf])
    eps = jax.random.uniform(k_e, (nf,), minval=0.0, maxval=cfg.fpa_eps)
    if codes is None:
        flip = (jax.random.uniform(k_m, (nf, H, W)) < eps[:, None, None]) & (xs == 0)
        rand = jax.random.randint(k_c, (nf, H, W), 1, 10)
    else:
        flip = (jax.random.uniform(k_m, (nf, H, W)) < eps[:, None, None]) & (ys != G.VOID)
        rand = jax.random.randint(k_c, (nf, H, W), 0, 10)
    y_corr = jnp.where(flip, rand, ys)
    zL0 = TCm.z0(cfg, hw, rng=None)[1]
    keys = jax.random.split(k_n, nf)

    def one(xx, yy, yc, kk, cc=None):
        emb = TCm.embed(p, cfg, xx) if cc is None else TCm.embed(p, cfg, xx, cc)
        zH, zL = (TCm.embed_answer(p, cfg, yc), zL0)
        ks = jax.random.split(kk, cfg.fpa_k)
        ces = []
        for j in range(cfg.fpa_k):
            zH, zL = TCm.segment(p, cfg, emb, zH, zL, rng=ks[j] if cfg.trm_beta > 0 else None, **drop_kw(cfg, ks[j]))
            logits, _ = TCm.readout(p, cfg, zH, xx.shape)
            logp = log_stablemax(logits) if cfg.loss_kind == 'stablemax' else jax.nn.log_softmax(logits, axis=-1)
            ce_map = -jnp.take_along_axis(logp, yy[..., None], axis=-1)[..., 0]
            if cc is None:
                ces.append(jnp.mean(ce_map))
            else:
                m = yy != G.VOID
                ces.append(jnp.sum(ce_map * m) / jnp.maximum(m.sum(), 1) + cfg.w_void * jnp.sum(ce_map * ~m) / jnp.maximum((~m).sum(), 1))
            zH, zL = (jax.lax.stop_gradient(zH), jax.lax.stop_gradient(zL))
        return jnp.mean(jnp.stack(ces))
    if codes is None:
        return jnp.mean(jax.vmap(one)(xs, ys, y_corr, keys))
    return jnp.mean(jax.vmap(one)(xs, ys, y_corr, keys, codes[:nf]))

def run_sot(a, cfg, state, opt, opt_state, sched, start_step, rng, dev, n_tasks, val, out, latest, ema, n_dev):
    T = cfg.T
    H = W = cfg.canvas
    hw = H * W
    TCm = {'trm': TC, 'dec': DC}[cfg.cell_kind]
    decarc = cfg.cell_kind == 'decarc'
    zshape = tuple(TCm.carry_shape(cfg, hw))
    B = a.batch // n_dev
    use_ema = ema is not None

    def init_carry():
        return dict(x=jnp.zeros((B, H, W), jnp.int32), y=jnp.zeros((B, H, W), jnp.int32), z=jnp.zeros((B,) + zshape, jnp.float32), steps=jnp.zeros((B,), jnp.int32), halted=jnp.ones((B,), bool), t=jnp.zeros((B,), jnp.int32))
    commit_on = cfg.cell_kind == 'dec' and bool(getattr(cfg, 'dec_commit', False))
    orbit_on = bool(getattr(a, 'sudoku_orbit_online', False))

    def sot_step(state, opt_state, carry, rng, ema_tree):
        rng, k_s, k_r, k_n, k_e1, k_e2 = jax.random.split(rng, 6)
        x_f, y_f, t_f, _ = E.sample_batch(k_s, dev, n_tasks, B)
        if orbit_on:
            x_f, y_f = SX.orbit_batch(jax.random.fold_in(k_s, 1), x_f, y_f)
        h = carry['halted']
        x = jnp.where(h[:, None, None], x_f, carry['x'])
        y = jnp.where(h[:, None, None], y_f, carry['y'])
        t = jnp.where(h, t_f, carry['t'])
        z_fresh = jax.vmap(lambda k: TCm.z0(cfg, hw, rng=k))(jax.random.split(k_r, B))
        z = jnp.where(h.reshape((B,) + (1,) * len(zshape)), z_fresh, carry['z'])
        steps = jnp.where(h, 0, carry['steps'])
        keys = jax.random.split(k_n, B)

        def loss_fn(st):
            p = st['model'][cfg.cell_kind]
            codes = jnp.zeros((B, 1), jnp.float32)

            def one(xx, yy, zz, kk, cc):
                if commit_on:
                    emb, _g = TCm.embed_effective(p, cfg, xx, zz[0])
                    lg_in, _ = TCm.readout(p, cfg, zz[0], xx.shape)
                    cl = TCm.commit_logits(p, zz[0])
                    tgt = (jnp.argmax(lg_in, axis=-1) == yy).reshape(-1).astype(jnp.float32)
                    fm = (xx == 0).reshape(-1).astype(jnp.float32)
                    bce = jnp.sum(optax.sigmoid_binary_cross_entropy(cl, tgt) * fm) / jnp.maximum(jnp.sum(fm), 1.0)
                else:
                    emb = TCm.embed(p, cfg, xx)
                    bce = jnp.zeros(())
                zH, zL = TCm.segment(p, cfg, emb, zz[0], zz[1], rng=kk if cfg.trm_beta > 0 else None, **drop_kw(cfg, kk))
                logits, q = TCm.readout(p, cfg, zH, xx.shape)
                logp = log_stablemax(logits) if cfg.loss_kind == 'stablemax' else jax.nn.log_softmax(logits, axis=-1)
                ce_map = -jnp.take_along_axis(logp, yy[..., None], axis=-1)[..., 0]
                ce = jnp.mean(ce_map)
                correct = jnp.all(jnp.argmax(logits, axis=-1) == yy)
                return (ce, q, correct, jnp.stack([zH, zL]), bce)
            ce, q, corr, z_new, bce = jax.vmap(one)(x, y, z, keys, codes)
            lm = jnp.mean(ce)
            q_halt = q[:, 0]
            q_loss = jnp.mean(optax.sigmoid_binary_cross_entropy(q_halt, corr.astype(jnp.float32)))
            total = lm + (0.5 * q_loss if a.act else 0.0)
            aux = dict(ce=lm, q_loss=q_loss, train_exact=jnp.mean(corr.astype(jnp.float32)), q_halt=q_halt, z_new=z_new)
            if commit_on:
                cb = jnp.mean(bce)
                total = total + cfg.dec_commit_w * cb
                aux['commit_bce'] = cb
            if cfg.fpa_k > 0:
                fce = field_fpa_loss(TCm, p, cfg, x, y, jax.random.fold_in(k_n, 1), hw, codes=None)
                total = total + cfg.fpa_w * fce
                aux['fpa_ce'] = fce
            return (total, aux)
        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state)
        scal = dict(ce=aux['ce'], q_loss=aux['q_loss'], train_exact=aux['train_exact'], **{'fpa_ce': aux['fpa_ce']} if 'fpa_ce' in aux else {}, **{'commit_bce': aux['commit_bce']} if 'commit_bce' in aux else {})
        if n_dev > 1:
            grads = jax.lax.pmean(grads, 'dp')
            loss = jax.lax.pmean(loss, 'dp')
            scal = jax.lax.pmean(scal, 'dp')
        updates, opt_state = opt.update(grads, opt_state, state)
        state = optax.apply_updates(state, updates)
        if use_ema:
            ema_tree = jax.tree.map(lambda e, s_: e * a.ema + s_ * (1.0 - a.ema), ema_tree, state)
        steps = steps + 1
        is_last = steps >= T
        halted = is_last
        if a.act:
            explore = jax.random.uniform(k_e1, (B,)) < a.halt_explore
            min_halt = jnp.where(explore, jax.random.randint(k_e2, (B,), 2, T + 1), 0)
            halted = (is_last | (aux['q_halt'] > 0)) & (steps >= min_halt)
        carry = dict(x=x, y=y, z=jax.lax.stop_gradient(aux['z_new']), steps=steps, halted=halted, t=t)
        scal['halt_frac'] = jnp.mean(halted.astype(jnp.float32))
        scal['mean_steps'] = jnp.mean(steps.astype(jnp.float32))
        return (state, opt_state, carry, loss, scal, rng, ema_tree)
    if n_dev > 1:
        step = jax.pmap(lambda st, os_, c, r, e: sot_step(st, os_, c, jax.random.fold_in(r, jax.lax.axis_index('dp')), e), axis_name='dp')
        rep = lambda tree: jax.tree.map(lambda v: jnp.stack([v] * n_dev), tree)
        state, opt_state = (rep(state), rep(opt_state))
        ema = rep(ema) if use_ema else None
        carry = rep(init_carry())
        rng = jax.random.split(rng, n_dev)
        first = lambda tree: jax.tree.map(lambda v: v[0], tree)
        print(f"SOT DP: {n_dev} devices, {B} rows/device; carry {('reset (resume)' if start_step else 'fresh')}{('; ONLINE ORBIT' if orbit_on else '')}{('; COMMIT HEAD tau %.2f w %.2f' % (cfg.dec_commit_tau, cfg.dec_commit_w) if commit_on else '')}", flush=True)
    else:
        step = jax.jit(sot_step)
        carry = init_carry()
        first = lambda tree: tree
        print(f"SOT: {B} rows; carry {('reset (resume)' if start_step else 'fresh')}", flush=True)
    metrics_f = open(out / 'metrics.jsonl', 'a')
    t_block = time.time()
    for i in range(start_step, a.steps):
        state, opt_state, carry, loss, scal, rng, ema = step(state, opt_state, carry, rng, ema)
        if (i + 1) % a.log_every == 0 or i + 1 == a.steps:
            dt = time.time() - t_block
            sps = a.log_every / dt if dt > 0 else 0.0
            sc = first(scal)
            lv = float(first(loss))
            rec = {'step': i + 1, 'loss': lv, 'ce_in': float(sc['ce']), 'q_loss': float(sc['q_loss']), **({'fpa_ce': float(sc['fpa_ce'])} if 'fpa_ce' in sc else {}), **({'commit_bce': float(sc['commit_bce'])} if 'commit_bce' in sc else {}), 'train_exact': float(sc['train_exact']), 'halt_frac': float(sc['halt_frac']), 'mean_steps': float(sc['mean_steps']), 'I_total': 0.0, 'A_total': 0.0, 'rule_H': 0.0, 'lr': float(sched(i + 1)), 'steps_per_sec': round(sps, 3), 't': time.strftime('%Y-%m-%dT%H:%M:%S')}
            metrics_f.write(json.dumps(rec) + '\n')
            metrics_f.flush()
            print(f"step {i + 1:6d}  loss {lv:.4f}  ce {rec['ce_in']:.4f}  q {rec['q_loss']:.4f}  train_exact {rec['train_exact']:.3f}  halt {rec['halt_frac']:.2f}  {sps:.2f} it/s", flush=True)
            t_block = time.time()
            if not math.isfinite(lv):
                nan_abort(out, i + 1, metrics_f)
        do_mon = a.monitor_every and val and ((i + 1) % a.monitor_every == 0 or i + 1 == a.steps)
        do_ck = (i + 1) % a.ckpt_every == 0 or i + 1 == a.steps
        if do_mon or do_ck:
            st1, os1, rng1 = (first(state), first(opt_state), first(rng))
            ema1 = first(ema) if use_ema else None
        if do_mon:
            t_m = time.time()
            mon = sudoku_monitor(st1, cfg, val[0][2])
            if use_ema:
                vk = [k for k in mon if k.startswith('val_t')][0]
                mon_e = sudoku_monitor(ema1, cfg, val[0][2])
                mon[vk + '_ema'] = mon_e[vk]
            mon['step'] = i + 1
            mon['wall_s'] = round(time.time() - t_m, 1)
            metrics_f.write(json.dumps({'monitor': mon}) + '\n')
            metrics_f.flush()
            print('  MONITOR step %d: %s (%ss)' % (i + 1, ' '.join((f'{k} {v:.3f}' for k, v in mon.items() if isinstance(v, float) and k != 'wall_s')), mon['wall_s']), flush=True)
            t_block = time.time()
        if do_ck:
            payload = {'state': st1, 'opt_state': os1, 'step': i + 1, 'rng': np.asarray(rng1), 'config': config_record(cfg), **({'state_ema': ema1} if use_ema else {})}
            E.save_ckpt(latest, payload)
            if (i + 1) % a.grid_every == 0 or i + 1 == a.steps:
                E.save_ckpt(out / f'ckpt_{i + 1:06d}.pkl', payload)
    metrics_f.close()
    print('DONE', flush=True)
