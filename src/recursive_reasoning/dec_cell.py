"""Research implementation; see docs/PROVENANCE.md and third_party/NOTICE.md."""
from __future__ import annotations
import math
import jax
import jax.numpy as jnp
from recursive_reasoning.config import Config
from recursive_reasoning.grid import VOCAB
from recursive_reasoning import trm_cell as TC
F = 9
PAD_LOGIT = -10000.0

def carry_shape(cfg: Config, hw: int=81):
    return (2, F, hw, cfg.dec_width)

def init_params(key, cfg: Config, hw: int=81):
    w, S = (cfg.dec_width, hw)
    ks = jax.random.split(key, 4 + 3 * cfg.trm_layers)
    blocks = []
    for i in range(cfg.trm_layers):
        b = {'mlp_t': TC._swiglu_init(ks[4 + 3 * i], S, cfg.trm_expansion), 'mlp': TC._swiglu_init(ks[5 + 3 * i], w, cfg.trm_expansion)}
        if cfg.dec_token_mixer == 'attn':
            assert w % cfg.dec_tok_dk == 0 and cfg.dec_tok_dk % 4 == 0, 'dec_width must divide by dec_tok_dk, dec_tok_dk by 4 (2D rotary)'
            kq, ko = jax.random.split(jax.random.fold_in(ks[4 + 3 * i], 7))
            del b['mlp_t']
            b['att_qkv'] = TC._linear_init(kq, w, 3 * w)
            b['att_o'] = TC._linear_init(ko, w, w)
        if cfg.dec_coupling:
            b['fc'] = TC._linear_init(ks[6 + 3 * i], w, w)
            if cfg.dec_coupling_kind == 'attn':
                assert w % cfg.dec_attn_heads == 0, 'dec_width must divide by dec_attn_heads'
                ka, kb = jax.random.split(jax.random.fold_in(ks[6 + 3 * i], 1))
                hd = cfg.dec_attn_heads * cfg.dec_attn_dk
                b['attn_q'] = TC._linear_init(ka, w, hd)
                b['attn_k'] = TC._linear_init(kb, w, hd)
        blocks.append(b)
    out = {'role_emb': TC._trunc_normal(ks[0], (3, w), 1.0 / math.sqrt(w)), 'lm_head': TC._trunc_normal(ks[2], (w,), 1.0 / math.sqrt(w)), 'q_head': {'w': jnp.zeros((w, 2)), 'b': jnp.full((2,), -5.0)}, 'blocks': blocks}
    if cfg.dec_commit:
        out['commit_head'] = {'w': TC._trunc_normal(ks[3], (w,), 1.0 / math.sqrt(w)), 'b': jnp.full((), -2.0)}
    return out

def init_states(cfg: Config):
    kH, kL = jax.random.split(jax.random.PRNGKey(TC.INIT_SEED))
    return (TC._trunc_normal(kH, (cfg.dec_width,), 1.0), TC._trunc_normal(kL, (cfg.dec_width,), 1.0))

def z0(cfg: Config, hw: int, rng=None):
    w = cfg.dec_width
    if cfg.trm_ri_sigma > 0 and rng is not None:
        return cfg.trm_ri_sigma * jax.random.normal(rng, (2, F, hw, w))
    H0, L0 = init_states(cfg)
    return jnp.stack([jnp.broadcast_to(H0, (F, hw, w)), jnp.broadcast_to(L0, (F, hw, w))])

def _rope2d(S: int, dk: int, base: float=10000.0):
    n = int(round(math.sqrt(S)))
    assert n * n == S, '2D rotary positions need a square grid'
    q = dk // 4
    inv = base ** (-jnp.arange(q) / q)
    r, c = jnp.divmod(jnp.arange(S), n)
    ang = jnp.concatenate([r[:, None] * inv[None, :], c[:, None] * inv[None, :]], axis=-1)
    ang = jnp.concatenate([ang[:, :q], ang[:, :q], ang[:, q:], ang[:, q:]], axis=-1)
    return (jnp.cos(ang), jnp.sin(ang))

def _rot_half2(x):
    a, b = jnp.split(x, 2, axis=-1)

    def rh(u):
        u1, u2 = jnp.split(u, 2, axis=-1)
        return jnp.concatenate([-u2, u1], axis=-1)
    return jnp.concatenate([rh(a), rh(b)], axis=-1)

def _drop(att, rate: float, key):
    """Inverted dropout on attention weights: keep each weight with probability 1 - rate, rescaled."""
    keep = jax.random.bernoulli(key, 1.0 - rate, att.shape)
    return jnp.where(keep, att / (1.0 - rate), jnp.zeros_like(att))

def _attn_tok(p, hf, dk: int, drop=None):
    S, w = hf.shape
    nh = w // dk
    q, k, v = jnp.split(hf @ p['att_qkv'], 3, axis=-1)
    q, k, v = (t.reshape(S, nh, dk) for t in (q, k, v))
    cos, sin = _rope2d(S, dk)
    cos, sin = (cos[:, None, :], sin[:, None, :])
    q = q * cos + _rot_half2(q) * sin
    k = k * cos + _rot_half2(k) * sin
    att = jax.nn.softmax(jnp.einsum('shd,thd->hst', q, k) / math.sqrt(dk), axis=-1)
    if drop is not None:
        att = _drop(att, *drop)
    out = jnp.einsum('hst,thd->shd', att, v).reshape(S, w) @ p['att_o']
    return TC._rms_norm(hf + out)

def _block(p, h, cfg: Config | None=None, drop_key=None):
    rate = getattr(cfg, 'dec_dropout', 0.0) if cfg is not None else 0.0
    k_tok = k_cpl = None
    if drop_key is not None and rate > 0:
        k_tok, k_cpl = jax.random.split(drop_key)

    def tok(hf, kf=None):
        if 'att_qkv' in p:
            return _attn_tok(p, hf, cfg.dec_tok_dk, None if kf is None else (rate, kf))
        ht = hf.T
        ht = TC._rms_norm(ht + TC._swiglu(p['mlp_t'], ht))
        return ht.T
    h = jax.vmap(tok)(h) if k_tok is None else jax.vmap(tok)(h, jax.random.split(k_tok, h.shape[0]))
    if 'fc' in p:
        if 'attn_q' in p:
            nh = cfg.dec_attn_heads
            dk = cfg.dec_attn_dk
            w = h.shape[-1]
            q = (h @ p['attn_q']).reshape(F, -1, nh, dk)
            k = (h @ p['attn_k']).reshape(F, -1, nh, dk)
            v = (h @ p['fc']).reshape(F, -1, nh, w // nh)
            e = jnp.einsum('fshd,gshd->fgsh', q, k) / math.sqrt(dk)
            e = jnp.where(jnp.eye(F, dtype=bool)[:, :, None, None], -1000000000.0, e)
            att = jax.nn.softmax(e, axis=1)
            if k_cpl is not None:
                att = _drop(att, rate, k_cpl)
            msg = jnp.einsum('fgsh,gshe->fshe', att, v).reshape(h.shape)
            h = TC._rms_norm(h + msg)
        else:
            others = (jnp.sum(h, axis=0, keepdims=True) - h) / (F - 1)
            h = TC._rms_norm(h + others @ p['fc'])
    return TC._rms_norm(h + TC._swiglu(p['mlp'], h))

def _stack(p, h, cfg: Config | None=None, drop_key=None):
    for i, b in enumerate(p['blocks']):
        h = _block(b, h, cfg, None if drop_key is None else jax.random.fold_in(drop_key, i))
    return h

def commit_logits(p, zH):
    return jnp.mean(jnp.einsum('fsw,w->sf', zH, p['commit_head']['w']), axis=-1) + p['commit_head']['b']

def embed_effective(p, cfg: Config, x_tokens, zH_in=None, active=True):
    emb_x = embed(p, cfg, x_tokens)
    if zH_in is None or not cfg.dec_commit or cfg.dec_commit_tau >= 1.0 or ('commit_head' not in p):
        return (emb_x, None)
    x = x_tokens.reshape(-1)
    d_star = jnp.argmax(jnp.einsum('fsw,w->sf', zH_in, p['lm_head']), axis=-1) + 1
    c = jax.nn.sigmoid(commit_logits(p, zH_in))
    free = x == 0
    gate = (c > cfg.dec_commit_tau) & free & jnp.asarray(active, bool)
    x_eff = jnp.where(gate, d_star, x).reshape(x_tokens.shape)
    emb_c = embed(p, cfg, x_eff)
    g_st = gate.astype(emb_x.dtype) + (c - jax.lax.stop_gradient(c)) * free.astype(emb_x.dtype) * jnp.asarray(active, emb_x.dtype)
    return (emb_x + g_st[None, :, None] * (emb_c - emb_x), gate)

def embed(p, cfg: Config, x_tokens):
    x = x_tokens.reshape(-1)
    digit = jnp.arange(1, F + 1)[:, None]
    role = jnp.where(x[None, :] == 0, 0, jnp.where(x[None, :] == digit, 1, 2))
    return math.sqrt(cfg.dec_width) * p['role_emb'][role]

def embed_answer(p, cfg: Config, y_grid):
    y = y_grid.reshape(-1)
    mine = y[None, :] == jnp.arange(1, F + 1)[:, None]
    return math.sqrt(cfg.dec_width) * p['role_emb'][jnp.where(mine, 1, 2)]

def segment(p, cfg: Config, emb, zH, zL, rng=None, drop_rng=None):
    """One outer iteration. drop_rng is passed only by the training forward of a recipe with
    dec_dropout > 0, so evaluation never drops; dec_single_state keeps one carry (the slow slot)."""
    lam, beta = (cfg.trm_lambda, cfg.trm_beta)
    n_keys = cfg.trm_h_cycles * (cfg.trm_l_cycles + 1)
    keys = list(jax.random.split(rng, n_keys)) if rng is not None and beta > 0 else [None] * n_keys
    dkeys = (list(jax.random.split(drop_rng, n_keys)) if drop_rng is not None and getattr(cfg, 'dec_dropout', 0.0) > 0
             else [None] * n_keys)
    stack_c = lambda p_, h_, dk_=None: _stack(p_, h_, cfg, dk_)
    stack = jax.checkpoint(stack_c) if cfg.remat else stack_c

    def step(z, inj, key, dkey=None):
        Fz = stack(p, z + inj) if dkey is None else stack(p, z + inj, dkey)
        z2 = z + (1.0 - lam) * (Fz - z) if lam > 0 else Fz
        if key is not None:
            z2 = z2 + beta * jax.random.normal(key, z2.shape)
        return z2
    k = 0
    if getattr(cfg, 'dec_single_state', False):
        z = zH
        for c in range(cfg.trm_h_cycles):
            for _ in range(cfg.trm_l_cycles + 1):
                z = step(z, emb, keys[k], dkeys[k])
                k += 1
            if c < cfg.trm_h_cycles - 1:
                z = jax.lax.stop_gradient(z)
        return (z, zL)
    for c in range(cfg.trm_h_cycles):
        for _ in range(cfg.trm_l_cycles):
            zL = step(zL, zH + emb, keys[k], dkeys[k])
            k += 1
        zH = step(zH, zL, keys[k], dkeys[k])
        k += 1
        if c < cfg.trm_h_cycles - 1:
            zH, zL = (jax.lax.stop_gradient(zH), jax.lax.stop_gradient(zL))
    return (zH, zL)

def readout(p, cfg: Config, zH, hw_shape):
    lg = jnp.einsum('fsw,w->sf', zH, p['lm_head'])
    S = lg.shape[0]
    left = jnp.full((S, 1), PAD_LOGIT, lg.dtype)
    right = jnp.full((S, VOCAB - F - 1), PAD_LOGIT, lg.dtype)
    logits = jnp.concatenate([left, lg, right], axis=1).reshape(tuple(hw_shape) + (VOCAB,))
    q = jnp.mean(zH, axis=(0, 1)) @ p['q_head']['w'] + p['q_head']['b']
    return (logits, q)

def forward_core(p, cfg: Config, fields, *, z_in=None, rng=None):
    H, W = (fields.shape[1], fields.shape[2])
    x_tokens = jnp.argmax(fields[..., 0], axis=0)
    emb, _gate = embed_effective(p, cfg, x_tokens, None if z_in is None else z_in[0])
    k_ri, k_seg = (None, None) if rng is None else tuple(jax.random.split(rng))
    z = z0(cfg, H * W, rng=k_ri) if z_in is None else z_in
    zH, zL = segment(p, cfg, emb, z[0], z[1], rng=k_seg)
    logits, q = readout(p, cfg, zH, (H, W))
    return (logits, q, jnp.stack([zH, zL]))
