"""Research implementation; see docs/PROVENANCE.md and third_party/NOTICE.md."""
from __future__ import annotations
import math
import jax
import jax.numpy as jnp
from recursive_reasoning.config import Config
from recursive_reasoning import cell as _cell
from recursive_reasoning.grid import VOCAB
RMS_EPS = 1e-05
INIT_SEED = 20260902

def _find_multiple(a: int, b: int) -> int:
    return -(a // -b) * b

def _trunc_normal(key, shape, std):
    return std * jax.random.truncated_normal(key, -2.0, 2.0, shape)

def _linear_init(key, n_in, n_out):
    return _trunc_normal(key, (n_in, n_out), 1.0 / math.sqrt(n_in))

def _swiglu_init(key, n, expansion):
    inter = _find_multiple(round(expansion * n * 2 / 3), 256)
    k1, k2 = jax.random.split(key)
    return {'gate_up': _linear_init(k1, n, 2 * inter), 'down': _linear_init(k2, inter, n)}

def _swiglu(p, x):
    gate, up = jnp.split(x @ p['gate_up'], 2, axis=-1)
    return jax.nn.silu(gate) * up @ p['down']

def _rms_norm(x):
    return x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + RMS_EPS)

def seq_len(cfg: Config, hw: int) -> int:
    return hw + cfg.trm_puzzle_emb_len

def init_params(key, cfg: Config, hw: int=81):
    S, hid = (seq_len(cfg, hw), cfg.trm_hidden)
    ks = jax.random.split(key, 2 + 2 * cfg.trm_layers)
    if getattr(cfg, 'trm_token_mixer', 'mlp') == 'group9':
        gm = cfg.trm_gm_dim
        blocks = []
        for i in range(cfg.trm_layers):
            k1, k2, k3, k4 = jax.random.split(ks[2 + 2 * i], 4)
            blocks.append({'gm': {'pin': _linear_init(k1, hid, gm), 'mix': _cell.init_group_mixer(k2, gm), 'pout': _linear_init(k3, gm, hid), 'pre': _linear_init(k4, hid, hid)}, 'mlp': _swiglu_init(ks[3 + 2 * i], hid, cfg.trm_expansion)})
    else:
        blocks = [{'mlp_t': _swiglu_init(ks[2 + 2 * i], S, cfg.trm_expansion), 'mlp': _swiglu_init(ks[3 + 2 * i], hid, cfg.trm_expansion)} for i in range(cfg.trm_layers)]
    return {'tok_emb': _trunc_normal(ks[0], (VOCAB, hid), 1.0 / math.sqrt(hid)), 'puzzle_emb': jnp.zeros((cfg.trm_puzzle_emb_len, hid)), 'lm_head': _linear_init(ks[1], hid, VOCAB), 'q_head': {'w': jnp.zeros((hid, 2)), 'b': jnp.full((2,), -5.0)}, 'blocks': blocks}

def init_states(cfg: Config, p=None):
    if p is not None and 'H_init' in p:
        return (jnp.asarray(p['H_init']), jnp.asarray(p['L_init']))
    kH, kL = jax.random.split(jax.random.PRNGKey(INIT_SEED))
    return (_trunc_normal(kH, (cfg.trm_hidden,), 1.0), _trunc_normal(kL, (cfg.trm_hidden,), 1.0))

def z0(cfg: Config, hw: int, rng=None, p=None):
    S, hid = (seq_len(cfg, hw), cfg.trm_hidden)
    if cfg.trm_ri_sigma > 0 and rng is not None:
        return cfg.trm_ri_sigma * jax.random.normal(rng, (2, S, hid))
    H0, L0 = init_states(cfg, p)
    return jnp.stack([jnp.broadcast_to(H0, (S, hid)), jnp.broadcast_to(L0, (S, hid))])

def _block(p, h, P=0):
    if 'gm' in p:
        g = p['gm']
        S, hid = h.shape
        cells = h[P:]
        c = (cells @ g['pin']).reshape(1, 9, 9, -1)
        mixed = _cell.group_mixer(g['mix'], c)[0].reshape(cells.shape[0], -1)
        cells2 = cells + (mixed - c.reshape(cells.shape[0], -1)) @ g['pout']
        prefix = h[:P] + (jnp.mean(cells, axis=0) @ g['pre'])[None, :]
        h = _rms_norm(jnp.concatenate([prefix, cells2], axis=0))
        return _rms_norm(h + _swiglu(p['mlp'], h))
    ht = h.T
    ht = _rms_norm(ht + _swiglu(p['mlp_t'], ht))
    h = ht.T
    return _rms_norm(h + _swiglu(p['mlp'], h))

def _stack(p, h, P=0):
    for b in p['blocks']:
        h = _block(b, h, P)
    return h

def embed(p, cfg: Config, x_tokens):
    e = jnp.concatenate([p['puzzle_emb'], p['tok_emb'][x_tokens.reshape(-1)]], axis=0)
    return math.sqrt(cfg.trm_hidden) * e

def carry_shape(cfg: Config, hw: int=81):
    return (2, seq_len(cfg, hw), cfg.trm_hidden)

def embed_answer(p, cfg: Config, y_grid):
    H0, _ = init_states(cfg, p)
    cells = math.sqrt(cfg.trm_hidden) * p['tok_emb'][y_grid.reshape(-1)]
    prefix = jnp.broadcast_to(H0, (cfg.trm_puzzle_emb_len, cfg.trm_hidden))
    return jnp.concatenate([prefix, cells], axis=0)

def segment(p, cfg: Config, emb, zH, zL, rng=None):
    lam, beta = (cfg.trm_lambda, cfg.trm_beta)
    n_keys = cfg.trm_h_cycles * (cfg.trm_l_cycles + 1)
    keys = list(jax.random.split(rng, n_keys)) if rng is not None and beta > 0 else [None] * n_keys
    P = cfg.trm_puzzle_emb_len

    def step(z, inj, key):
        F = _stack(p, z + inj, P)
        z2 = z + (1.0 - lam) * (F - z) if lam > 0 else F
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

def readout(p, cfg: Config, zH, hw_shape):
    P = cfg.trm_puzzle_emb_len
    logits = (zH[P:] @ p['lm_head']).reshape(tuple(hw_shape) + (VOCAB,))
    q = zH[0] @ p['q_head']['w'] + p['q_head']['b']
    return (logits, q)

def forward_core(p, cfg: Config, fields, *, z_in=None, rng=None):
    H, W = (fields.shape[1], fields.shape[2])
    x_tokens = jnp.argmax(fields[..., 0], axis=0)
    emb = embed(p, cfg, x_tokens)
    k_ri, k_seg = (None, None) if rng is None else tuple(jax.random.split(rng))
    z = z0(cfg, H * W, rng=k_ri, p=p) if z_in is None else z_in
    zH, zL = segment(p, cfg, emb, z[0], z[1], rng=k_seg)
    logits, q = readout(p, cfg, zH, (H, W))
    return (logits, q, jnp.stack([zH, zL]))
