"""Research implementation; see docs/PROVENANCE.md and third_party/NOTICE.md."""
from __future__ import annotations
import jax
import jax.numpy as jnp
from recursive_reasoning.config import Config
from recursive_reasoning.grid import VOID, NUM_COLORS, CANVAS
from recursive_reasoning.model import iterate, iterate_eq, size_candidates, size_mixture_probs, VOCAB

def log_stablemax(x):
    neg = x < 0
    xs = jnp.where(neg, x, 0.0)
    s = jnp.where(neg, 1.0 / (1.0 - xs + 1e-30), x + 1.0)
    return jnp.log(s) - jnp.log(jnp.sum(s, axis=-1, keepdims=True))

def _step_loss(out, x_canvas, y_canvas, mask, cfg: Config):
    if cfg.loss_kind == 'stablemax':
        logp = log_stablemax(out.logits)
    else:
        logp = jax.nn.log_softmax(out.logits, axis=-1)
    ce_map = -jnp.take_along_axis(logp, y_canvas[..., None], axis=-1)[..., 0]
    n_in = jnp.maximum(mask.sum(), 1)
    n_out = jnp.maximum((~mask).sum(), 1)
    ce_in = jnp.sum(ce_map * mask) / n_in
    ce_out = jnp.sum(ce_map * ~mask) / n_out
    if cfg.cell_kind in ('trm', 'dec', 'decarc'):
        return (ce_in + cfg.w_void * ce_out, ce_in)
    cands = size_candidates(x_canvas)
    h_true = jnp.sum(jnp.any(mask, axis=1))
    w_true = jnp.sum(jnp.any(mask, axis=0))
    p_h = size_mixture_probs(out.size_sel_h, out.size_h, cands[0])
    p_w = size_mixture_probs(out.size_sel_w, out.size_w, cands[1])
    size_ce = -jnp.log(p_h[jnp.clip(h_true - 1, 0, 29)] + 1e-09) - jnp.log(p_w[jnp.clip(w_true - 1, 0, 29)] + 1e-09)
    if cfg.flux_floors:
        floors = [float(x) for x in cfg.flux_floors.split(',')]
        assert len(floors) == cfg.scales, 'one floor per scale'
        flux_toll = jnp.sum(jax.nn.relu(out.flux - jnp.asarray(floors)))
    else:
        flux_toll = jnp.sum(out.flux)
    total = ce_in + cfg.w_void * ce_out + cfg.lambda_size * size_ce + cfg.beta_flux * flux_toll + cfg.beta_flux_nl * jnp.sum(out.flux_attn) + cfg.beta_flux_obj * jnp.sum(out.flux_obj)
    return (total, ce_in)

def pair_loss(params, cfg: Config, x_canvas, y_canvas, *, tau: float, rng=None, task_vec=None, labels_x=None, yprev_init=None, y0_probs=None, z0=None, t_norm_fixed=None, z_fresh=None):
    mask = y_canvas != VOID
    k_fpa = None
    if cfg.equilibrium and cfg.fpa_k > 0 and (rng is not None):
        rng, k_fpa = jax.random.split(rng)
    carry = None
    if cfg.equilibrium and (y0_probs is not None or z0 is not None or t_norm_fixed is not None):
        outs, _, y_last, z_last = iterate_eq(params, cfg, x_canvas, tau=tau, rng=rng, task_vec=task_vec, y0_probs=y0_probs, z0=z0, t_norm_fixed=t_norm_fixed, return_z=True, z_fresh=z_fresh)
        carry = (y_last, z_last)
    else:
        outs = iterate(params, cfg, x_canvas, tau=tau, rng=rng, task_vec=task_vec, labels_x=labels_x, yprev_init=yprev_init)
    losses, ces = zip(*(_step_loss(o, x_canvas, y_canvas, mask, cfg) for o in outs))
    total = jnp.mean(jnp.stack(losses))
    aux = {'ce_in_last': ces[-1], 'flux_last': outs[-1].flux, 'flux_attn_last': outs[-1].flux_attn, 'flux_obj_last': outs[-1].flux_obj, 'rule_entropy_last': -jnp.sum(outs[-1].rule_q * jnp.log(outs[-1].rule_q + 1e-09), axis=-1)}
    if k_fpa is not None:
        k_e, k_m, k_c, k_roll = jax.random.split(k_fpa, 4)
        eps = jax.random.uniform(k_e, (), minval=0.0, maxval=cfg.fpa_eps)
        flip = jax.random.bernoulli(k_m, eps, y_canvas.shape) & mask
        rand = jax.random.randint(k_c, y_canvas.shape, 0, NUM_COLORS).astype(jnp.int32)
        y_corr = jnp.where(flip, rand, y_canvas.astype(jnp.int32))
        y0 = jax.nn.one_hot(y_corr, VOCAB).transpose(2, 0, 1)
        outs_fp, _, _ = iterate_eq(params, cfg, x_canvas, tau=tau, rng=k_roll, task_vec=task_vec, t_total=cfg.fpa_k, y0_probs=y0, t_norm_fixed=1.0)
        l_fp, c_fp = zip(*(_step_loss(o, x_canvas, y_canvas, mask, cfg) for o in outs_fp))
        total = total + cfg.fpa_w * jnp.mean(jnp.stack(l_fp))
        aux['fpa_ce_last'] = c_fp[-1]
    if carry is not None:
        aux['carry_y'] = jax.lax.stop_gradient(carry[0])
        aux['carry_z'] = jax.lax.stop_gradient(carry[1])
        aux['exact_last'] = jnp.all((jnp.argmax(outs[-1].logits, axis=-1) == y_canvas) | ~mask)
    return (total, aux)

def batch_loss(params, cfg: Config, x_batch, y_batch, *, tau: float, rng=None, task_vecs=None, labels_x=None, weights=None, yprev_batch=None):
    keys = None if rng is None else jax.random.split(rng, x_batch.shape[0])
    args, axes = ([x_batch, y_batch], [0, 0])
    if keys is not None:
        args.append(keys)
        axes.append(0)
    if task_vecs is not None:
        args.append(task_vecs)
        axes.append(0)
    if labels_x is not None:
        args.append(labels_x)
        axes.append(0)
    if yprev_batch is not None:
        args.append(yprev_batch)
        axes.append(0)

    def f(x, y, *rest):
        i = 0
        k = tv = lx = yp = None
        if keys is not None:
            k = rest[i]
            i += 1
        if task_vecs is not None:
            tv = rest[i]
            i += 1
        if labels_x is not None:
            lx = rest[i]
            i += 1
        if yprev_batch is not None:
            yp = rest[i]
        return pair_loss(params, cfg, x, y, tau=tau, rng=k, task_vec=tv, labels_x=lx, yprev_init=yp)
    losses, aux = jax.vmap(f, in_axes=tuple(axes))(*args)
    if weights is None:
        return (jnp.mean(losses), jax.tree.map(jnp.mean, aux))
    w = weights / jnp.maximum(jnp.sum(weights), 1e-09)
    return (jnp.sum(losses * w), jax.tree.map(jnp.mean, aux))
