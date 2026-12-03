"""Interventions of the natural-conflict experiment (Appendix A.7.1): the readout-orthogonal
slow-state transplant, its norm- and angle-matched random control, and a forward update with
selected spatial attention edges removed. Extracted unchanged from the registered analysis."""

import math

import numpy as np

def project(h, v):
    """h (..., w), v (w,) -> (parallel, perpendicular) with parallel = (h.v / v.v) v; scores h.v are carried by `parallel` alone."""
    v = np.asarray(v, np.float64); h = np.asarray(h, np.float64)
    coef = (h @ v) / (v @ v)
    par = coef[..., None] * v
    return par, h - par

def rotate_matched(perp_r, perp_d, lm, rng):
    """Per vector: a random readout-orthogonal direction at the same angle from perp_r as perp_d is, scaled to |perp_d| (angle- and norm-matched)."""
    vhat = lm / np.linalg.norm(lm); nr = np.linalg.norm(perp_r, axis=-1, keepdims=True); nd = np.linalg.norm(perp_d, axis=-1, keepdims=True)
    ur = perp_r / np.maximum(nr, 1e-30); cos = np.clip((perp_r * perp_d).sum(-1, keepdims=True) / np.maximum(nr * nd, 1e-30), -1, 1); th = np.arccos(cos)
    g = rng.standard_normal(perp_r.shape); g -= (g @ vhat)[..., None] * vhat; g -= (g * ur).sum(-1, keepdims=True) * ur
    g /= np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-30)
    return nd * (np.cos(th) * ur + np.sin(th) * g), th[..., 0]

def variants(states, pid, di, weight, gate):
    recipient, donor = states[di], states[1-di]
    base = recipient[0].astype(np.float64)
    fixed, r = project(base, weight)
    _, d = project(donor[0].astype(np.float64), weight)
    rnd, _ = rotate_matched(r, d, weight, np.random.default_rng([20261201, 4, pid, di]))
    for a, b in ((d, rnd), (d-r, rnd-r)):
        n1, n2 = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        dev = np.abs(n1-n2).max() / max(n1.max(), 1e-12)
        gate["relative_norm_or_displacement"] = max(gate["relative_norm_or_displacement"], float(dev))
    out = []
    base_scores = base @ weight
    for null_value in (d, rnd):
        carry = recipient.copy()
        carry[0] = fixed + null_value
        scores = carry[0].astype(np.float64) @ weight
        gate["max_score_shift"] = max(gate["max_score_shift"], float(np.abs(scores-base_scores).max()))
        gate["current_flips"] += int(np.count_nonzero(scores.argmax(0) != base_scores.argmax(0)))
        assert np.array_equal(carry[1], recipient[1])
        out.append(carry)
    return out

def masked_update(model):
    """Run the checkpoint's inference graph with a selective mask in its spatial softmax.
    The masked block is the native dec_cell._block restricted to this architecture
    (spatial and inter-digit attention, no dropout). All other operations use the
    native graph. Only the tracing of this new JIT substitutes the block.
    """
    dc, jax, jnp, m = model.DC, model.jax, model.jnp, model.M
    assert getattr(model.cfg, "dec_dropout", 0) == 0 and model.cfg.dec_coupling_kind == model.cfg.dec_token_mixer == "attn"
    native = dc._block

    def advance(params, x, tv, carry, mask):
        def block(p, h, cfg, drop_key=None):
            assert drop_key is None
            def spatial(field, edge_mask):
                cells, width = field.shape
                dk = cfg.dec_tok_dk
                heads = width // dk
                q, k, v = (t.reshape(cells, heads, dk) for t in jnp.split(field @ p["att_qkv"], 3, axis=-1))
                cosine, sine = dc._rope2d(cells, dk)
                q = q * cosine[:, None, :] + dc._rot_half2(q) * sine[:, None, :]
                k = k * cosine[:, None, :] + dc._rot_half2(k) * sine[:, None, :]
                logits = jnp.einsum("shd,thd->hst", q, k) / math.sqrt(dk)
                att = jax.nn.softmax(jnp.where(edge_mask[None, :, :], -jnp.inf, logits), axis=-1)
                update = jnp.einsum("hst,thd->shd", att, v).reshape(cells, width) @ p["att_o"]
                return dc.TC._rms_norm(field + update)

            h = jax.vmap(spatial)(h, mask)
            nh, dk, width = cfg.dec_attn_heads, cfg.dec_attn_dk, h.shape[-1]
            q = (h @ p["attn_q"]).reshape(dc.F, -1, nh, dk)
            k = (h @ p["attn_k"]).reshape(dc.F, -1, nh, dk)
            v = (h @ p["fc"]).reshape(dc.F, -1, nh, width // nh)
            scores = jnp.einsum("fshd,gshd->fgsh", q, k) / math.sqrt(dk)
            att = jax.nn.softmax(jnp.where(jnp.eye(dc.F, dtype=bool)[:, :, None, None], -1e9, scores), axis=1)
            message = jnp.einsum("fgsh,gshe->fshe", att, v).reshape(h.shape)
            h = dc.TC._rms_norm(h + message)
            return dc.TC._rms_norm(h + dc.TC._swiglu(p["mlp"], h))

        dc._block = block
        try:
            fields = m.build_fields_soft(x, model._void1)
            out = m.forward_fields(params, model.cfg, fields, t_norm=0.0, tau=1.0, rng=None, task_vec=tv, z_in=carry)
            return out.logits
        finally:
            dc._block = native

    return jax.jit(jax.vmap(advance, in_axes=(None, 0, None, 0, 0)))
