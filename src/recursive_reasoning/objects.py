"""Research implementation; see docs/PROVENANCE.md and third_party/NOTICE.md."""
from __future__ import annotations
import jax
import jax.numpy as jnp
from recursive_reasoning.grid import CANVAS, VOID
MODES = ('color4', 'color8', 'nonblack4')
_BIG = CANVAS * CANVAS + 7

def _shifts(conn8: bool):
    s4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    return s4 + ([(-1, -1), (-1, 1), (1, -1), (1, 1)] if conn8 else [])

def _shift(a, dy, dx, fill):
    H, W = a.shape
    p = jnp.pad(a, 1, constant_values=fill)
    return jax.lax.dynamic_slice(p, (1 - dy, 1 - dx), (H, W))

def connected_components(canvas, mode: str):
    H, W = canvas.shape
    idx = jnp.arange(H * W, dtype=jnp.int32).reshape(H, W)
    if mode == 'nonblack4':
        mask = (canvas != 0) & (canvas != VOID)
        conn8 = False
    elif mode in ('color4', 'color8'):
        mask = canvas != VOID
        conn8 = mode == 'color8'
    else:
        raise ValueError(mode)

    def connected(dy, dx):
        n_mask = _shift(mask, dy, dx, False)
        if mode == 'nonblack4':
            return mask & n_mask
        n_val = _shift(canvas, dy, dx, VOID)
        return mask & n_mask & (canvas == n_val)
    conn = [(dy, dx, connected(dy, dx)) for dy, dx in _shifts(conn8)]

    def body(labels):
        new = labels
        for dy, dx, c in conn:
            n_lab = _shift(labels, dy, dx, _BIG)
            new = jnp.where(c, jnp.minimum(new, n_lab), new)
        return new

    def cond(state):
        labels, changed = state
        return changed

    def step(state):
        labels, _ = state
        new = body(labels)
        return (new, jnp.any(new != labels))
    labels0 = idx
    labels, _ = jax.lax.while_loop(cond, step, (labels0, jnp.array(True)))
    return labels

def component_mean(z, labels):
    C, H, W, d = z.shape
    seg = labels.reshape(-1)
    zf = z.reshape(C, H * W, d)
    sums = jax.vmap(lambda x: jax.ops.segment_sum(x, seg, num_segments=H * W))(zf)
    counts = jax.ops.segment_sum(jnp.ones((H * W,)), seg, num_segments=H * W)
    means = sums / jnp.maximum(counts, 1.0)[None, :, None]
    return means[:, seg, :].reshape(C, H, W, d)
