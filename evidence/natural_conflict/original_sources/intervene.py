"""Run the registered transplant / peer-block factorial on the frozen selected histories."""
import json
import math
from pathlib import Path

import numpy as np

from pilot import Engine, OUT, t_engine
from screen import check_protocol
import rebuttal_p1p2
import rebuttal_p25


def masked_update(model):
    """Run the checkpoint's inference graph with a selective mask in its spatial softmax.
    The masked block is the native dec_cell._block restricted to this architecture
    (spatial and inter-digit attention, no dropout). All other operations use the
    native graph. Only the tracing of this new JIT substitutes the block.
    """
    dc, jax, jnp, m = model.DC, model.jax, model.jnp, model.M
    assert model.cfg.dec_dropout == 0 and model.cfg.dec_coupling_kind == model.cfg.dec_token_mixer == "attn"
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


def variants(states, pid, di, weight, gate):
    recipient, donor = states[di], states[1-di]
    base = recipient[0].astype(np.float64)
    fixed, r = rebuttal_p1p2.project(base, weight)
    _, d = rebuttal_p1p2.project(donor[0].astype(np.float64), weight)
    rnd, _ = rebuttal_p25.rotate_matched(r, d, weight, np.random.default_rng([20261201, 4, pid, di]))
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


def interval_report(ys, y0):
    # ys[puzzle, direction, transplant, mask]; y0 is the donor/recipient natural label.
    sign = np.sign(y0[:, ::-1] - y0)
    aligned = ((ys[:, :, 0] - ys[:, :, 1]) * sign[:, :, None]).mean(axis=1)
    columns = np.column_stack((aligned, aligned[:, 2] - aligned[:, 1]))
    rng = np.random.default_rng([20261201, 5])
    draws = rng.integers(0, len(columns), size=(10000, len(columns)))
    means = columns[draws].mean(axis=1)
    intervals = np.percentile(means, [2.5, 97.5], axis=0)
    return {key: dict(estimate=float(columns[:, i].mean()), ci=intervals[:, i].tolist()) for i,key in
            enumerate(("D_intact","D_conflict","D_other","D_other_minus_D_conflict"))}


def main():
    check_protocol()
    for name, expected in json.loads((OUT / "screen_hashes.json").read_text()).items():
        assert t_engine.sha(OUT / name) == expected, name
    s = np.load(OUT / "screen.npz", allow_pickle=False)
    states = np.load(OUT / "selected_carries.npy", mmap_mode="r")
    ix, edges, alts, y0 = (s[k] for k in ("index", "edge", "alt", "y"))
    pid = s["ids"][ix]
    puzzles = s["puzzles"][ix]
    native_next = s["predictions"][:, 1, ix].transpose(1,0,2)
    model = Engine("S1@44000")
    forward = masked_update(model)
    gates = dict(current_flips=0, max_score_shift=0., relative_norm_or_displacement=0., native_endpoint_mismatch=0, native_grid_mismatch=0)
    chosen = np.zeros((len(ix), 2, 2, 3, 2), dtype=np.int8)
    mask_template = np.zeros((9, 81, 81), bool)
    # Each two-puzzle group uses a single shape of 28 rows: two native controls plus twelve intervention rows per puzzle.
    for start in range(0,len(ix),2):
        rows, z, q, masks = [], [], [], []
        for p in range(start, min(start+2, len(ix))):
            w, r, digit = edges[p]
            edge_masks = [mask_template.copy() for _ in range(3)]
            edge_masks[1][digit-1, [w,r], [r,w]] = True
            edge_masks[2][digit-1, [w,r], alts[p]] = True
            assert np.all(np.array([m.sum() for m in edge_masks]) == [0,2,2])
            assert not (edge_masks[1] & edge_masks[2]).any()
            for di in (0,1):
                rows.append((p,di,-1,0)); z.append(states[p,di]); q.append(puzzles[p]); masks.append(edge_masks[0])
                for v,carry in enumerate(variants(states[p], int(pid[p]), di, model.lm, gates)):
                    for b,mask in enumerate(edge_masks):
                        rows.append((p,di,v,b)); z.append(carry); q.append(puzzles[p]); masks.append(mask)
        n = len(rows)
        while len(q) < 28:
            z.append(z[0]); masks.append(masks[0]); q.append(q[0])
        logits = forward(model.params, model.place(q), model.tvj, np.stack(z), np.stack(masks))
        disp = model.disp(logits)[:n]
        for (p,di,v,b), grid in zip(rows, disp):
            w,r,_ = edges[p]
            if v == -1:
                diff = grid != native_next[p,di]
                gates["native_grid_mismatch"] += int(diff.sum())
                gates["native_endpoint_mismatch"] += int(diff[[w,r]].sum())
            else:
                chosen[p,di,v,b] = grid[[w,r]]
        if start % 10 == 0: print("Evaluated intervention groups", start+1, flush=True)
    assert gates["native_endpoint_mismatch"] == gates["current_flips"] == 0, gates
    assert gates["max_score_shift"] < 1e-4 and gates["relative_norm_or_displacement"] < 1e-9, gates
    changed = chosen != edges[:,2,None,None,None,None]
    ys = changed[...,0].astype(np.int8) - changed[...,1].astype(np.int8)
    np.savez_compressed(OUT / "intervention_records.npz", pid=pid, edge=edges, alternatives=alts, native_y=y0, endpoint_digits=chosen, y=ys)
    summary = dict(n_screened=len(s["ids"]), n_raw=int((s["raw"]>0).sum()), n_match=int((s["counts"].sum((1,2))>0).sum()),
                   n_included=len(pid), gates=gates, results=interval_report(ys,y0), endpoint="departure from initial duplicated digit")
    summary["supports_pathway"] = all(summary["results"][k]["ci"][0] > 0 for k in ("D_intact","D_other","D_other_minus_D_conflict"))
    summary["hashes"] = {k:t_engine.sha(OUT / k) for k in ("intervene.py","intervention_records.npz","CONFIRMATION_PROTOCOL.md")}
    (OUT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
