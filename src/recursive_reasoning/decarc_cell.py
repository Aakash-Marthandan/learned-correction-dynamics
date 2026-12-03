"""Research implementation; see docs/PROVENANCE.md and third_party/NOTICE.md."""
from __future__ import annotations
import functools
import math
import numpy as np
import jax
import jax.numpy as jnp
from recursive_reasoning.config import Config
from recursive_reasoning.grid import VOCAB, VOID, NUM_COLORS
from recursive_reasoning import trm_cell as TC
F = NUM_COLORS
ROLE_MINE, ROLE_OTHER, ROLE_OUT = (0, 1, 2)

def carry_shape(cfg: Config, hw: int):
    return (2, F, hw, cfg.dec_width)

def init_params(key, cfg: Config, hw: int):
    w, nh = (cfg.dec_width, cfg.decarc_heads)
    assert w % nh == 0, 'dec_width must divide by decarc_heads'
    ks = jax.random.split(key, 8 + 4 * cfg.trm_layers)
    blocks = []
    for i in range(cfg.trm_layers):
        ka, kb, kc, kd = jax.random.split(ks[8 + 4 * i], 4)
        b = {'attn': {'q': TC._linear_init(ka, w, w), 'k': TC._linear_init(kb, w, w), 'v': TC._linear_init(kc, w, w), 'o': TC._linear_init(kd, w, w)}, 'mlp': TC._swiglu_init(ks[8 + 4 * i + 1], w, cfg.trm_expansion)}
        if cfg.dec_coupling:
            b['fc'] = TC._linear_init(ks[8 + 4 * i + 2], w, w)
        blocks.append(b)
    out = {'role_emb': TC._trunc_normal(ks[0], (3, w), 1.0 / math.sqrt(w)), 'pos_emb': TC._trunc_normal(ks[1], (hw, w), 1.0 / math.sqrt(w)), 'task_proj': TC._linear_init(ks[2], cfg.d_task, w), 'lm_head': TC._trunc_normal(ks[3], (w,), 1.0 / math.sqrt(w)), 'void_head': {'w': TC._trunc_normal(ks[4], (w,), 1.0 / math.sqrt(w)), 'b': jnp.zeros(())}, 'q_head': {'w': jnp.zeros((w, 2)), 'b': jnp.full((2,), -5.0)}, 'blocks': blocks}
    if cfg.dec_commit:
        out['commit_head'] = {'w': TC._trunc_normal(ks[5], (w,), 1.0 / math.sqrt(w)), 'b': jnp.full((), -2.0)}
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
EVAL_START_SEED = 20260915
EVAL_STARTS = ('buffers', 'symfix', 'fieldfix', 'rifix')
EVAL_START_INVARIANT = ('buffers', 'symfix', 'fieldfix')

@functools.lru_cache(maxsize=8)
def _eval_start_draw(kind: str, hw: int, w: int, sigma: float):
    g = np.random.default_rng([EVAL_START_SEED, {'symfix': 1, 'fieldfix': 2, 'rifix': 3}[kind]])
    shape = {'symfix': (2, 1, 1, w), 'fieldfix': (2, 1, hw, w), 'rifix': (2, F, hw, w)}[kind]
    return (sigma * g.standard_normal(shape)).astype(np.float32)

def z0_eval(cfg: Config, hw: int, kind: str | None=None):
    kind = cfg.decarc_eval_start if kind is None else kind
    assert kind in EVAL_STARTS, kind
    if kind == 'buffers' or cfg.trm_ri_sigma <= 0:
        return z0(cfg, hw)
    g = _eval_start_draw(kind, hw, cfg.dec_width, float(cfg.trm_ri_sigma))
    return jnp.broadcast_to(jnp.asarray(g), (2, F, hw, cfg.dec_width))

def _attention(pa, h, nh: int):
    Fd, S, w = h.shape
    dk = w // nh
    q = (h @ pa['q']).reshape(Fd, S, nh, dk)
    k = (h @ pa['k']).reshape(Fd, S, nh, dk)
    v = (h @ pa['v']).reshape(Fd, S, nh, dk)
    e = jnp.einsum('fshd,fthd->fhst', q, k) / math.sqrt(dk)
    att = jax.nn.softmax(e, axis=-1)
    o = jnp.einsum('fhst,fthd->fshd', att, v).reshape(Fd, S, w)
    return o @ pa['o']

def _block(p, h, cfg: Config):
    h = TC._rms_norm(h + _attention(p['attn'], h, cfg.decarc_heads))
    if 'fc' in p:
        others = (jnp.sum(h, axis=0, keepdims=True) - h) / (F - 1)
        h = TC._rms_norm(h + others @ p['fc'])
    return TC._rms_norm(h + TC._swiglu(p['mlp'], h))

def _stack(p, h, cfg: Config):
    for b in p['blocks']:
        h = _block(b, h, cfg)
    return h

def roles_of(x_tokens):
    x = x_tokens.reshape(-1)
    colour = jnp.arange(F)[:, None]
    return jnp.where(x[None, :] == VOID, ROLE_OUT, jnp.where(x[None, :] == colour, ROLE_MINE, ROLE_OTHER))

def task_tokens(p, code):
    return code @ p['task_proj']

def embed(p, cfg: Config, x_tokens, code=None):
    w = cfg.dec_width
    emb = math.sqrt(w) * (p['role_emb'][roles_of(x_tokens)] + p['pos_emb'][None, :, :])
    if code is not None:
        emb = emb + task_tokens(p, code)[:, None, :]
    return emb

def embed_answer(p, cfg: Config, y_grid):
    return math.sqrt(cfg.dec_width) * (p['role_emb'][roles_of(y_grid)] + p['pos_emb'][None, :, :])

def segment(p, cfg: Config, emb, zH, zL, rng=None):
    lam, beta = (cfg.trm_lambda, cfg.trm_beta)
    n_keys = cfg.trm_h_cycles * (cfg.trm_l_cycles + 1)
    keys = list(jax.random.split(rng, n_keys)) if rng is not None and beta > 0 else [None] * n_keys
    stack_c = lambda p_, h_: _stack(p_, h_, cfg)
    stack = jax.checkpoint(stack_c) if cfg.remat else stack_c

    def step(z, inj, key):
        Fz = stack(p, z + inj)
        z2 = z + (1.0 - lam) * (Fz - z) if lam > 0 else Fz
        if key is not None:
            z2 = z2 + beta * jax.random.normal(key, z2.shape)
        return z2
    k = 0
    for c in range(cfg.trm_h_cycles):
        for _ in range(cfg.trm_l_cycles):
            zL = step(zL, zH + emb, keys[k])
            k += 1
        zH = step(zH, zL, keys[k])
        k += 1
        if c < cfg.trm_h_cycles - 1:
            zH, zL = (jax.lax.stop_gradient(zH), jax.lax.stop_gradient(zL))
    return (zH, zL)

def commit_logits(p, zH):
    return jnp.mean(jnp.einsum('fsw,w->sf', zH, p['commit_head']['w']), axis=-1) + p['commit_head']['b']

def readout(p, cfg: Config, zH, hw_shape):
    lg = jnp.einsum('fsw,w->sf', zH, p['lm_head'])
    void = jnp.mean(zH, axis=0) @ p['void_head']['w'] + p['void_head']['b']
    logits = jnp.concatenate([lg, void[:, None]], axis=1)
    assert logits.shape[1] == VOCAB and VOID == F
    logits = logits.reshape(tuple(hw_shape) + (VOCAB,))
    q = jnp.mean(zH, axis=(0, 1)) @ p['q_head']['w'] + p['q_head']['b']
    return (logits, q)

def forward_core(p, cfg: Config, fields, *, task_vec=None, z_in=None, rng=None):
    assert not cfg.dec_commit or cfg.dec_commit_tau >= 1.0, 'DEC-ARC: the commit head trains only (no hardening on ARC)'
    H, W = (fields.shape[1], fields.shape[2])
    x_tokens = jnp.argmax(fields[..., 0], axis=0)
    emb = embed(p, cfg, x_tokens, task_vec)
    k_ri, k_seg = (None, None) if rng is None else tuple(jax.random.split(rng))
    if z_in is not None:
        z = z_in
    elif rng is None:
        z = z0_eval(cfg, H * W)
    else:
        z = z0(cfg, H * W, rng=k_ri)
    zH, zL = segment(p, cfg, emb, z[0], z[1], rng=k_seg)
    logits, q = readout(p, cfg, zH, (H, W))
    return (logits, q, jnp.stack([zH, zL]))

def size_from_logits(logits):
    non_void = jnp.argmax(logits, axis=-1) != VOID
    H, W = non_void.shape
    rows = jnp.any(non_void, axis=1)
    cols = jnp.any(non_void, axis=0)
    h = jnp.max(jnp.where(rows, jnp.arange(H), -1)) + 1
    w = jnp.max(jnp.where(cols, jnp.arange(W), -1)) + 1
    h = jnp.clip(h, 1, 30)
    w = jnp.clip(w, 1, 30)
    return (jax.nn.one_hot(h - 1, 30), jax.nn.one_hot(w - 1, 30))
