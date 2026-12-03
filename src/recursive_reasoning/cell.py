"""Research implementation; see docs/PROVENANCE.md and third_party/NOTICE.md."""
from __future__ import annotations
import math
import jax
import jax.numpy as jnp

def _linear_init(key, n_in, n_out, scale=None):
    scale = scale if scale is not None else 1.0 / math.sqrt(n_in)
    return {'w': jax.random.normal(key, (n_in, n_out)) * scale, 'b': jnp.zeros((n_out,))}

def _linear(p, x):
    return x @ p['w'] + p['b']

def init_mixer(key, d):
    k1, k2 = jax.random.split(key)
    n_in = 16 * d
    hidden = 4 * d
    return {'l1': _linear_init(k1, n_in, hidden), 'l2': _linear_init(k2, hidden, 4 * d)}

def mixer(p, z):
    C, H, W, d = z.shape
    zbar = jnp.mean(z, axis=0, keepdims=True)
    row = jnp.mean(z, axis=2, keepdims=True)
    col = jnp.mean(z, axis=1, keepdims=True)
    aug = jnp.concatenate([z, jnp.broadcast_to(zbar, z.shape), jnp.broadcast_to(row, z.shape), jnp.broadcast_to(col, z.shape)], axis=-1)
    padded = jnp.pad(aug, ((0, 0), (1, 1), (1, 1), (0, 0)))
    Hb, Wb = ((H + 2) // 2, (W + 2) // 2)
    blocks = padded.reshape(C, Hb, 2, Wb, 2, 4 * d).transpose(0, 1, 3, 2, 4, 5)
    flat = blocks.reshape(C, Hb, Wb, 16 * d)
    h = jax.nn.gelu(_linear(p['l1'], flat))
    delta = _linear(p['l2'], h).reshape(C, Hb, Wb, 2, 2, d)
    delta = delta.transpose(0, 1, 3, 2, 4, 5).reshape(C, Hb * 2, Wb * 2, d)
    return z + delta[:, 1:H + 1, 1:W + 1, :]

def init_pool_split(key, d, d_b, arity: int=2):
    k1, k2 = jax.random.split(key)
    n_in = arity * arity * d
    return {'kept': _linear_init(k1, n_in, d), 'stream': _linear_init(k2, n_in, 2 * d_b)}

def pool_split(p, z, d_b, arity: int=2):
    C, H, W, d = z.shape
    a = arity
    u = z.reshape(C, H // a, a, W // a, a, d).transpose(0, 1, 3, 2, 4, 5)
    u = u.reshape(C, H // a, W // a, a * a * d)
    kept = jax.nn.gelu(_linear(p['kept'], u))
    stats = _linear(p['stream'], u)
    mu, log_sigma = (stats[..., :d_b], stats[..., d_b:])
    log_sigma = jnp.clip(log_sigma, -6.0, 2.0)
    return (kept, mu, log_sigma)

def stream_kl(mu, log_sigma):
    return 0.5 * jnp.sum(mu ** 2 + jnp.exp(2 * log_sigma) - 2 * log_sigma - 1.0)

def init_attention(key, d, d_a):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return {'q': _linear_init(k1, d, d), 'k': _linear_init(k2, d, d), 'vib': _linear_init(k3, d, 2 * d_a), 'o': _linear_init(k4, d_a, d, scale=0.01)}

def attention(p, z, rng=None):
    C, H, W, d = z.shape
    zbar = jnp.mean(z, axis=0).reshape(H * W, d)
    q, k = (_linear(p['q'], zbar), _linear(p['k'], zbar))
    a = jax.nn.softmax(q @ k.T / math.sqrt(d), axis=-1)
    stats = _linear(p['vib'], z.reshape(C, H * W, d))
    d_a = stats.shape[-1] // 2
    mu, log_sigma = (stats[..., :d_a], jnp.clip(stats[..., d_a:], -6.0, 2.0))
    if rng is not None:
        m = mu + jnp.exp(log_sigma) * jax.random.normal(rng, mu.shape)
    else:
        m = mu
    flux = stream_kl(mu, log_sigma)
    out = jnp.einsum('ts,csa->cta', a, m)
    return (z + _linear(p['o'], out).reshape(C, H, W, d), flux)

def init_film(key, d, n_points=2):
    k1, k2 = jax.random.split(key)
    return {'l1': _linear_init(k1, 2, 16), 'l2': _linear_init(k2, 16, n_points * 2 * d, scale=0.001)}

def film_params(p, s_norm, t_norm, d):
    x = jnp.array([s_norm, t_norm])
    out = _linear(p['l2'], jax.nn.gelu(_linear(p['l1'], x)))
    out = out.reshape(-1, 2, d)
    return (out[:, 0, :], out[:, 1, :])

def film(z, gamma, beta):
    return z * (1.0 + gamma) + beta

def init_inject(key, d_b, d):
    return {'proj': _linear_init(key, d_b, d)}

def inject(p, z, b, gate):
    return z + _linear(p['proj'], b * gate)

def upsample(z, arity: int=2):
    return jnp.repeat(jnp.repeat(z, arity, axis=1), arity, axis=2)
N_GROUP = 9
PART_TYPES = 4

def init_group_mixer(key, d):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return {'l1': _linear_init(k1, 2 * N_GROUP * d, 2 * d), 'l2': _linear_init(k2, 2 * d, N_GROUP * d), 'type_emb': jax.random.normal(k3, (PART_TYPES, d)) * 0.1, 'slot_emb': jax.random.normal(k4, (N_GROUP, d)) * 0.1}

def _group_apply(p, zg, zbg, ptype):
    C, Gn, S, d = zg.shape
    m = zg + p['type_emb'][ptype] + p['slot_emb'][None, None, :, :]
    aug = jnp.concatenate([m, zbg], axis=-1).reshape(C, Gn, 2 * S * d)
    h = jax.nn.gelu(_linear(p['l1'], aug))
    return _linear(p['l2'], h).reshape(C, Gn, S, d)

def group_mixer(p, z):
    C, H, W, d = z.shape
    zb = jnp.broadcast_to(jnp.mean(z, axis=0, keepdims=True), z.shape)
    if H == 3 and W == 3:
        zg = z.reshape(C, 1, N_GROUP, d)
        zbg = zb.reshape(C, 1, N_GROUP, d)
        delta = _group_apply(p, zg, zbg, 3).reshape(C, H, W, d)
        return z + delta
    assert H == 9 and W == 9, (H, W)

    def box_view(t):
        return t.reshape(C, 3, 3, 3, 3, d).transpose(0, 1, 3, 2, 4, 5).reshape(C, N_GROUP, N_GROUP, d)

    def box_unview(t):
        return t.reshape(C, 3, 3, 3, 3, d).transpose(0, 1, 3, 2, 4, 5).reshape(C, 9, 9, d)
    d_rows = _group_apply(p, z, zb, 0)
    d_cols = _group_apply(p, z.transpose(0, 2, 1, 3), zb.transpose(0, 2, 1, 3), 1).transpose(0, 2, 1, 3)
    d_box = box_unview(_group_apply(p, box_view(z), box_view(zb), 2))
    return z + (d_rows + d_cols + d_box) / 3.0
