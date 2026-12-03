"""Research implementation; see docs/PROVENANCE.md and third_party/NOTICE.md."""
from __future__ import annotations
from typing import NamedTuple
import jax
import jax.numpy as jnp
from recursive_reasoning import cell
from recursive_reasoning import objects as OBJ
from recursive_reasoning import trm_cell
from recursive_reasoning import dec_cell
from recursive_reasoning import decarc_cell
from recursive_reasoning.config import Config
from recursive_reasoning.grid import CANVAS, NUM_COLORS, VOCAB, VOID
N_FIELDS = VOCAB
ROLE_OF_FIELD = jnp.array([1] + [0] * 9 + [2], dtype=jnp.int32)
SYMMETRIC_FIELDS = tuple(range(1, NUM_COLORS))
N_SIZE_CANDS = 8
OBJ_ENC_MODES = ('color4', 'color8', 'nonblack4')
OBJ_DEC_MODES = ('color4', 'color8', 'nonblack4', 'yprev')
N_OBJ_STREAMS = len(OBJ_ENC_MODES) + len(OBJ_DEC_MODES)
D_OBJ = 6

class StepOutput(NamedTuple):
    logits: jax.Array
    size_h: jax.Array
    size_w: jax.Array
    flux: jax.Array
    flux_attn: jax.Array
    rule_q: jax.Array
    h_ir: jax.Array
    size_sel_h: jax.Array
    size_sel_w: jax.Array
    flux_obj: jax.Array
    z_fine: jax.Array

def init_params(key, cfg: Config):
    ks = list(jax.random.split(key, 24))
    d, db = (cfg.d, cfg.d_b)
    r_dim = cfg.M * cfg.d_code

    def lin(k, i, o, scale=None):
        return cell._linear_init(k, i, o, scale)
    eq = {'eq': {'eta': jnp.zeros(()), 'eta_z': jnp.zeros(()), 'alpha_z': jnp.asarray(cfg.z_gate_init), **({'alpha1': jnp.asarray(1.0986123), 'alpha2': jnp.asarray(-1.0986123)} if cfg.eq_coupled else {}), **({'z_gain': jnp.ones((d,))} if cfg.z_norm else {})}} if cfg.equilibrium else {}
    if cfg.cell_kind == 'trm':
        return {**eq, 'trm': trm_cell.init_params(ks[0], cfg, hw=cfg.canvas * cfg.canvas)}
    if cfg.cell_kind == 'dec':
        return {**eq, 'dec': dec_cell.init_params(ks[0], cfg, hw=cfg.canvas * cfg.canvas)}
    if cfg.cell_kind == 'decarc':
        return {**eq, 'decarc': decarc_cell.init_params(ks[0], cfg, hw=cfg.canvas * cfg.canvas)}
    return {**eq, 'embed': {'w': jax.random.normal(ks[0], (d, 2, 3, 3)) * 0.3, 'b': jnp.zeros((d,))}, 'role_emb': jax.random.normal(ks[1], (3, d)) * 0.3, 'color_bias': jnp.zeros((N_FIELDS, d)), 'enc': {'mixer': cell.init_group_mixer(ks[2], d) if cfg.mixer_kind == 'group9' else cell.init_mixer(ks[2], d), 'pool': cell.init_pool_split(ks[3], d, db, cfg.pool_arity), 'attn': cell.init_attention(ks[4], d, cfg.d_a), 'film': cell.init_film(ks[5], d)}, 'ir_proj': lin(ks[6], 3 * d, cfg.d_ir), 'codebook': jax.random.normal(ks[7], (cfg.K, cfg.d_code)) / jnp.sqrt(cfg.d_code), 'rule_query': jax.random.normal(ks[8], (cfg.M, cfg.d_ir, cfg.d_code)) / jnp.sqrt(cfg.d_ir), 'dec_init': lin(ks[9], cfg.d_ir + r_dim, d), 'dec': {'mixer': cell.init_group_mixer(ks[10], d) if cfg.mixer_kind == 'group9' else cell.init_mixer(ks[10], d), 'attn': cell.init_attention(ks[11], d, cfg.d_a), 'film': cell.init_film(ks[12], d), 'inject': cell.init_inject(ks[13], db, d)}, 'gate': {'l1': lin(ks[14], r_dim + cfg.scales, 16), 'l2': lin(ks[15], 16, db, scale=0.01)}, 'readout': {'w': jax.random.normal(ks[16], (d,)) / jnp.sqrt(d), 'role_b': jnp.zeros((3,))}, 'canvas': {'l1': lin(ks[17], cfg.d_ir + r_dim + 60, 64), 'h': lin(ks[18], 64, 30), 'w': lin(ks[19], 64, 30), 'sel': lin(ks[22], 64, 2 * N_SIZE_CANDS)}, 'task_proj': {'e_ir': lin(ks[20], cfg.d_task, cfg.d_ir), 'e_cb': lin(ks[21], cfg.d_task, N_FIELDS * d, scale=0.01)}} | _init_obj(ks[23], cfg, d, r_dim, lin)

def _init_obj(key, cfg: Config, d, r_dim, lin):
    if not cfg.use_obj:
        return {}
    kk = list(jax.random.split(key, 2 * N_OBJ_STREAMS + 2))
    streams = []
    for i in range(N_OBJ_STREAMS):
        streams.append({'vib': lin(kk[2 * i], d, 2 * D_OBJ), 'out': lin(kk[2 * i + 1], D_OBJ, d, scale=0.01)})
    return {'obj': {'streams': streams, 'gate_enc': {'w': jax.random.normal(kk[-2], (len(OBJ_ENC_MODES), cfg.d_task)) * 0.1, 'b': jnp.full((len(OBJ_ENC_MODES),), 2.0)}, 'gate_dec': {'w': jax.random.normal(kk[-1], (len(OBJ_DEC_MODES), r_dim)) * 0.1, 'b': jnp.full((len(OBJ_DEC_MODES),), 2.0)}}}

def carry_shape(cfg: Config):
    hw = cfg.canvas * cfg.canvas
    if cfg.cell_kind == 'trm':
        return trm_cell.carry_shape(cfg, hw)
    if cfg.cell_kind == 'dec':
        return dec_cell.carry_shape(cfg, hw)
    if cfg.cell_kind == 'decarc':
        return decarc_cell.carry_shape(cfg, hw)
    return None

def count_params(tree) -> int:
    return sum((x.size for x in jax.tree.leaves(tree)))

def _embed(params, fields):
    x = fields.transpose(0, 3, 1, 2)
    z = jax.lax.conv_general_dilated(x, params['embed']['w'], window_strides=(1, 1), padding='SAME', dimension_numbers=('NCHW', 'OIHW', 'NCHW')).transpose(0, 2, 3, 1) + params['embed']['b']
    z = z + params['role_emb'][ROLE_OF_FIELD][:, None, None, :]
    z = z + params['color_bias'][:, None, None, :]
    return z

def _obj_stream(p_s, z, labels, rng):
    agg = OBJ.component_mean(z, labels)
    mu_ls = cell._linear(p_s['vib'], agg)
    mu = mu_ls[..., :D_OBJ]
    log_sigma = jnp.clip(mu_ls[..., D_OBJ:], -6.0, 2.0)
    if rng is not None:
        b = mu + jnp.exp(log_sigma) * jax.random.normal(rng, mu.shape)
    else:
        b = mu
    return (cell._linear(p_s['out'], b), cell.stream_kl(mu, log_sigma))

def forward_fields(params, cfg: Config, fields, *, t_norm: float, tau: float, rng=None, task_vec=None, labels_obj=None, z_in=None, rule_override=None) -> StepOutput:
    d, db, S = (cfg.d, cfg.d_b, cfg.scales)
    if cfg.cell_kind in ('trm', 'dec', 'decarc'):
        if cfg.cell_kind == 'decarc':
            logits, _q, z_fine = decarc_cell.forward_core(params['decarc'], cfg, fields, task_vec=task_vec, z_in=z_in, rng=rng)
        else:
            core = trm_cell.forward_core if cfg.cell_kind == 'trm' else dec_cell.forward_core
            logits, _q, z_fine = core(params[cfg.cell_kind], cfg, fields, z_in=z_in, rng=rng)
        zeros = jnp.zeros
        return StepOutput(logits=logits, size_h=zeros((30,)), size_w=zeros((30,)), flux=zeros((S,)), flux_attn=zeros((S,)), rule_q=jnp.full((cfg.M, cfg.K), 1.0 / cfg.K), h_ir=zeros((cfg.d_ir,)), size_sel_h=zeros((N_SIZE_CANDS,)), size_sel_w=zeros((N_SIZE_CANDS,)), flux_obj=zeros((N_OBJ_STREAMS,)), z_fine=z_fine)
    z = _embed(params, fields)
    if z_in is not None:
        if cfg.z_norm == 'rms':
            zn = z_in * jax.lax.rsqrt(jnp.mean(z_in * z_in, axis=-1, keepdims=True) + 1e-06)
            z = z + params['eq']['alpha_z'] * (zn * params['eq']['z_gain'])
        else:
            z = z + params['eq']['alpha_z'] * z_in
    cb_t = None
    if task_vec is not None:
        cb_t = cell._linear(params['task_proj']['e_cb'], task_vec).reshape(N_FIELDS, d)
        z = z + cb_t[:, None, None, :]
    flux_obj = [jnp.zeros(())] * N_OBJ_STREAMS
    use_obj = cfg.use_obj and labels_obj is not None
    if use_obj:
        ge = params['obj']['gate_enc']
        g_enc = jax.nn.sigmoid(ge['b'] + (ge['w'] @ task_vec if task_vec is not None else jnp.zeros((len(OBJ_ENC_MODES),))))
        for i, mode in enumerate(OBJ_ENC_MODES):
            sub = None
            if rng is not None:
                rng, sub = jax.random.split(rng)
            upd, kl = _obj_stream(params['obj']['streams'][i], z, labels_obj[mode], sub)
            z = z + g_enc[i] * upd
            flux_obj[i] = kl

    def split(r):
        return jax.random.split(r) if r is not None else (None, None)
    _mix = cell.group_mixer if cfg.mixer_kind == 'group9' else cell.mixer
    streams, flux = ([], [])
    flux_nl = [jnp.zeros(())] * S
    for s in range(S):
        s_norm = s / max(S - 1, 1)
        gammas, betas = cell.film_params(params['enc']['film'], s_norm, t_norm, d)
        z = cell.film(_mix(params['enc']['mixer'], z), gammas[0], betas[0])
        if z.shape[1] <= cfg.attn_max_hw:
            rng, sub = split(rng)
            z, a_s = cell.attention(params['enc']['attn'], z, rng=sub)
            flux_nl[s] = flux_nl[s] + a_s
        kept, mu, log_sigma = cell.pool_split(params['enc']['pool'], z, db, cfg.pool_arity)
        if rng is not None:
            rng, sub = jax.random.split(rng)
            b = mu + jnp.exp(log_sigma) * jax.random.normal(sub, mu.shape)
        else:
            b = mu
        streams.append(b)
        flux.append(cell.stream_kl(mu, log_sigma))
        z = cell.film(kept, gammas[1], betas[1])
    top = z[:, 0, 0, :]
    sym = jnp.mean(top[jnp.array(SYMMETRIC_FIELDS)], axis=0)
    h_ir = jax.nn.gelu(cell._linear(params['ir_proj'], jnp.concatenate([sym, top[0], top[VOID]])))
    if task_vec is not None:
        h_ir = h_ir + cell._linear(params['task_proj']['e_ir'], task_vec)
    E = params['codebook']
    rule_q, rule_vecs = ([], [])
    for m in range(cfg.M):
        if rule_override is not None:
            q = rule_override[m]
        else:
            logits_k = h_ir @ params['rule_query'][m] @ E.T / tau
            q = jax.nn.softmax(logits_k)
        rule_q.append(q)
        rule_vecs.append(q @ E)
    r = jnp.concatenate(rule_vecs)
    zd = jax.nn.gelu(cell._linear(params['dec_init'], jnp.concatenate([h_ir, r])))
    zd = jnp.broadcast_to(zd, (N_FIELDS, 1, 1, d))
    zd = zd + params['role_emb'][ROLE_OF_FIELD][:, None, None, :]
    zd = zd + params['color_bias'][:, None, None, :]
    if cb_t is not None:
        zd = zd + cb_t[:, None, None, :]
    for s in reversed(range(S)):
        s_norm = s / max(S - 1, 1)
        s_onehot = jax.nn.one_hot(s, S)
        g = jax.nn.sigmoid(cell._linear(params['gate']['l2'], jax.nn.gelu(cell._linear(params['gate']['l1'], jnp.concatenate([r, s_onehot])))))
        zd = cell.inject(params['dec']['inject'], zd, streams[s], g)
        zd = cell.upsample(zd, cfg.pool_arity)
        gammas, betas = cell.film_params(params['dec']['film'], s_norm, t_norm, d)
        zd = cell.film(_mix(params['dec']['mixer'], zd), gammas[0], betas[0])
        if zd.shape[1] <= cfg.attn_max_hw:
            rng, sub = split(rng)
            zd, a_s = cell.attention(params['dec']['attn'], zd, rng=sub)
            flux_nl[s] = flux_nl[s] + a_s
        zd = cell.film(zd, gammas[1], betas[1])
    if use_obj:
        gd = params['obj']['gate_dec']
        g_dec = jax.nn.sigmoid(gd['b'] + gd['w'] @ r)
        n_e = len(OBJ_ENC_MODES)
        for j, mode in enumerate(OBJ_DEC_MODES):
            sub = None
            if rng is not None:
                rng, sub = jax.random.split(rng)
            upd, kl = _obj_stream(params['obj']['streams'][n_e + j], zd, labels_obj[mode], sub)
            zd = zd + g_dec[j] * upd
            flux_obj[n_e + j] = kl
    logits = jnp.einsum('chwd,d->chw', zd, params['readout']['w'])
    logits = logits + params['readout']['role_b'][ROLE_OF_FIELD][:, None, None]
    logits = logits.transpose(1, 2, 0)
    x_occ = 1.0 - fields[VOID, :, :, 0]
    h_in = jnp.clip(jnp.round(jnp.sum(jnp.max(x_occ, axis=1))).astype(jnp.int32) - 1, 0, 29)
    w_in = jnp.clip(jnp.round(jnp.sum(jnp.max(x_occ, axis=0))).astype(jnp.int32) - 1, 0, 29)
    extent = jnp.concatenate([jax.nn.one_hot(h_in, 30), jax.nn.one_hot(w_in, 30)])
    hc = jax.nn.gelu(cell._linear(params['canvas']['l1'], jnp.concatenate([h_ir, r, extent])))
    sel = cell._linear(params['canvas']['sel'], hc)
    return StepOutput(logits=logits, size_h=cell._linear(params['canvas']['h'], hc), size_w=cell._linear(params['canvas']['w'], hc), flux=jnp.stack(flux), flux_attn=jnp.stack(flux_nl), rule_q=jnp.stack(rule_q), h_ir=h_ir, size_sel_h=sel[:N_SIZE_CANDS], size_sel_w=sel[N_SIZE_CANDS:], flux_obj=jnp.stack(flux_obj), z_fine=zd)

def size_candidates(x_canvas):
    mask = x_canvas != VOID
    h_in = jnp.sum(jnp.any(mask, axis=1)).astype(jnp.int32)
    w_in = jnp.sum(jnp.any(mask, axis=0)).astype(jnp.int32)
    colored = mask & (x_canvas != 0)
    occ_r = jnp.sum(jnp.any(colored, axis=1)).astype(jnp.int32)
    occ_c = jnp.sum(jnp.any(colored, axis=0)).astype(jnp.int32)
    counts = jnp.stack([jnp.sum(x_canvas == c) for c in range(1, NUM_COLORS)])
    top1 = jnp.max(counts).astype(jnp.int32)

    def axis(a, b, occ):
        return jnp.stack([a, b, 2 * a, 3 * a, (a + 1) // 2, (a + 2) // 3, occ, top1])
    cands = jnp.stack([axis(h_in, w_in, occ_r), axis(w_in, h_in, occ_c)])
    return jnp.clip(cands, 1, 30)

def decode_size(cfg: Config, out, x_canvas):
    if cfg.cell_kind == 'decarc':
        return decarc_cell.size_from_logits(out.logits)
    cands = size_candidates(x_canvas)
    return (size_mixture_probs(out.size_sel_h, out.size_h, cands[0]), size_mixture_probs(out.size_sel_w, out.size_w, cands[1]))

def size_mixture_probs(sel_logits, off_logits, cands):
    q = jax.nn.softmax(sel_logits)
    poff = jax.nn.softmax(off_logits)
    sizes = jnp.arange(1, 31)
    idx = sizes[None, :] - cands[:, None] + 15
    valid = (idx >= 0) & (idx < 30)
    contrib = jnp.where(valid, jnp.take(poff, jnp.clip(idx, 0, 29)), 0.0)
    return q @ contrib

def build_fields(x_canvas, yprev_canvas):
    fx = jax.nn.one_hot(x_canvas, VOCAB).transpose(2, 0, 1)
    fy = jax.nn.one_hot(yprev_canvas, VOCAB).transpose(2, 0, 1)
    return jnp.stack([fx, fy], axis=-1)

def build_fields_soft(x_canvas, y_probs):
    fx = jax.nn.one_hot(x_canvas, VOCAB).transpose(2, 0, 1)
    return jnp.stack([fx, y_probs], axis=-1)

def eq_etas(params, cfg: Config):
    eta = cfg.eta_floor + (1.0 - cfg.eta_floor) * jax.nn.sigmoid(params['eq']['eta'])
    eta_z = jax.nn.sigmoid(params['eq']['eta_z'])
    if cfg.eta_fixed > 0:
        eta = jnp.asarray(cfg.eta_fixed, dtype=eta.dtype)
    if cfg.eta_z_fixed > 0:
        eta_z = jnp.asarray(cfg.eta_z_fixed, dtype=eta_z.dtype)
    return (eta, eta_z)

def iterate_eq(params, cfg: Config, x_canvas, *, tau: float, rng=None, task_vec=None, t_total=None, y0_probs=None, t_norm_fixed=None, z0=None, return_z=False, z_fresh=None):
    T = t_total if t_total is not None else cfg.T
    void_can = jnp.full(jnp.shape(x_canvas), VOID, dtype=jnp.int32)
    y = jax.nn.one_hot(void_can, VOCAB).transpose(2, 0, 1) if y0_probs is None else y0_probs
    eta, eta_z = eq_etas(params, cfg)
    if cfg.eq_coupled:
        a1 = jax.nn.sigmoid(params['eq']['alpha1'])
        a2 = jax.nn.sigmoid(params['eq']['alpha2'])
    outs, residuals = ([], [])
    z_c = z0
    K = max(1, int(getattr(cfg, 'inner_k', 1)))
    hard_p = float(getattr(cfg, 'hard_p', 0.0))
    for t in range(T):
        ramp = min(t, cfg.T - 1) / max(cfg.T - 1, 1)
        if t_norm_fixed is None:
            t_norm = ramp
        elif isinstance(t_norm_fixed, (int, float)):
            t_norm = float(t_norm_fixed)
        else:
            t_norm = jnp.where(t_norm_fixed < 0, ramp, t_norm_fixed)
        for _k in range(K):
            step_rng = None
            if rng is not None:
                rng, step_rng = jax.random.split(rng)
            if cfg.remat:
                if isinstance(t_norm, float):

                    def _fwd(p, yp, r, tv, zc, _t=t_norm):
                        return forward_fields(p, cfg, build_fields_soft(x_canvas, yp), t_norm=_t, tau=tau, rng=r, task_vec=tv, z_in=None if zc.ndim == 1 else zc)
                    out = jax.checkpoint(_fwd)(params, y, step_rng, task_vec, z_c if z_c is not None else jnp.zeros(1))
                else:

                    def _fwd_t(p, yp, r, tv, zc, tn):
                        return forward_fields(p, cfg, build_fields_soft(x_canvas, yp), t_norm=tn, tau=tau, rng=r, task_vec=tv, z_in=None if zc.ndim == 1 else zc)
                    out = jax.checkpoint(_fwd_t)(params, y, step_rng, task_vec, z_c if z_c is not None else jnp.zeros(1), t_norm)
            else:
                out = forward_fields(params, cfg, build_fields_soft(x_canvas, y), t_norm=t_norm, tau=tau, rng=step_rng, task_vec=task_vec, z_in=z_c)
            if z_c is None:
                z_c = out.z_fine
            elif z_fresh is not None and t == 0 and (_k == 0):
                z_c = jnp.where(z_fresh, out.z_fine, z_c + eta_z * (out.z_fine - z_c))
            else:
                z_c = z_c + eta_z * (out.z_fine - z_c)
        p = jax.nn.softmax(out.logits, axis=-1).transpose(2, 0, 1)
        if hard_p > 0 and rng is not None:
            rng, k_h = jax.random.split(rng)
            p_hard = jax.nn.one_hot(jnp.argmax(out.logits, axis=-1), VOCAB).transpose(2, 0, 1)
            p_st = p + jax.lax.stop_gradient(p_hard - p)
            p = jnp.where(jax.random.bernoulli(k_h, hard_p), p_st, p)
        y_new = a1 * y + a2 * p if cfg.eq_coupled else y + eta * (p - y)
        if cfg.ni_sigma > 0 and rng is not None:
            rng, k_ni = jax.random.split(rng)
            xi = jax.random.normal(k_ni, y_new.shape)
            xi = xi - xi.mean(axis=0, keepdims=True)
            y_new = jnp.clip(y_new + cfg.ni_sigma * xi, 0.0, None)
            y_new = y_new / jnp.maximum(jnp.sum(y_new, axis=0, keepdims=True), 1e-06)
        residuals.append(jnp.mean(jnp.abs(y_new - y)))
        y = y_new
        outs.append(out)
    if return_z:
        return (outs, residuals, y, z_c)
    return (outs, residuals, y)

def iterate(params, cfg: Config, x_canvas, *, tau: float, rng=None, task_vec=None, labels_x=None, yprev_init=None) -> list[StepOutput]:
    if cfg.equilibrium:
        y0 = None if yprev_init is None else jax.nn.one_hot(jnp.asarray(yprev_init, dtype=jnp.int32), VOCAB).transpose(2, 0, 1)
        outs, _, _ = iterate_eq(params, cfg, x_canvas, tau=tau, rng=rng, task_vec=task_vec, y0_probs=y0)
        return outs
    yprev = jnp.full(jnp.shape(x_canvas), VOID, dtype=jnp.int32) if yprev_init is None else jnp.asarray(yprev_init, dtype=jnp.int32)
    labs_x = None
    if cfg.use_obj:
        if labels_x is not None:
            labs_x = {m: labels_x[i] for i, m in enumerate(OBJ_ENC_MODES)}
        else:
            labs_x = {m: OBJ.connected_components(x_canvas, m) for m in OBJ_ENC_MODES}
    _H, _W = jnp.shape(x_canvas)
    identity_labels = jnp.arange(_H * _W, dtype=jnp.int32).reshape(_H, _W)
    outs = []
    for t in range(cfg.T):
        t_norm = t / max(cfg.T - 1, 1)
        step_rng = None
        if rng is not None:
            rng, step_rng = jax.random.split(rng)
        labels_obj = None
        if cfg.use_obj:
            lab_y = identity_labels if t == 0 else OBJ.connected_components(yprev, 'nonblack4')
            labels_obj = labs_x | {'yprev': lab_y}
        if cfg.remat:

            def _fwd(p, f, r, tv, lo, _t=t_norm):
                return forward_fields(p, cfg, f, t_norm=_t, tau=tau, rng=r, task_vec=tv, labels_obj=lo)
            out = jax.checkpoint(_fwd)(params, build_fields(x_canvas, yprev), step_rng, task_vec, labels_obj)
        else:
            out = forward_fields(params, cfg, build_fields(x_canvas, yprev), t_norm=t_norm, tau=tau, rng=step_rng, task_vec=task_vec, labels_obj=labels_obj)
        outs.append(out)
        yprev = jnp.argmax(out.logits, axis=-1)
    return outs
