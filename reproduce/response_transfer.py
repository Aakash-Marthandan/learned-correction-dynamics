#!/usr/bin/env python3
"""Recount Tables 19, 20 and 30 (Appendices A.7 and A.13) from compact saved observations (NumPy only).

Run from the repository root: python reproduce/response_transfer.py --check
This redoes the statistics, not model inference. See evidence/response_transfer/README.md.
"""
if not __debug__:
    raise SystemExit("Run without -O or -OO: verification requires assertions.")

from pathlib import Path
import argparse
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence/response_transfer"


def read_npz(name):
    with np.load(DATA / name, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def partner_index(ids, directions):
    out = np.empty(len(ids), dtype=int)
    for group in np.unique(ids):
        rows = np.flatnonzero(ids == group)
        assert len(rows) == 2 and set(directions[rows]) == {0, 1}
        out[rows] = rows[::-1]
    return out


def centered(y):
    # Four correction masks are centered separately within every history and dose.
    return y - y.mean(axis=-1, keepdims=True)


def design(c, intact, partners):
    return np.column_stack((c[partners, intact].ravel(),
                            c[:, intact].ravel(), np.ones(len(c) * 12)))


def beta(x, y):
    return float(np.linalg.lstsq(x, y, rcond=None)[0][0])


def clustered_interval(x, ys, groups, signs, seed, draws):
    """Joint whole-cluster bootstrap, retaining directions and all 12 challenges.

    Per-cluster normal equations are sufficient statistics for the *same* OLS
    fit. Original random draw order is preserved; batched solves only change
    floating-point summation order. Both sides use the same cluster weights.
    """
    clusters = np.unique(groups)
    xx = np.stack([x[groups == c].T @ x[groups == c] for c in clusters])
    xy = np.stack([x[groups == c].T @ np.column_stack(ys)[groups == c]
                   for c in clusters])
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, draws, 500):
        n = min(500, draws - start)
        selected = rng.integers(0, len(clusters), (n, len(clusters)))
        weights = np.zeros((n, len(clusters)), dtype=float)
        np.add.at(weights, (np.arange(n)[:, None], selected), 1)
        a = np.einsum("bg,gij->bij", weights, xx)
        b = np.einsum("bg,gjk->bjk", weights, xy)
        # Registered donor-identification check: residual donor information
        # after projecting onto recipient and intercept exceeds 1e-9 of total.
        v = a[:, 1:, 0]
        residual = a[:, 0, 0] - np.einsum("bi,bij,bj->b", v, np.linalg.pinv(a[:, 1:, 1:]), v)
        identified = (a[:, 0, 0] > 1e-300) & (residual > 1e-9 * a[:, 0, 0])
        values = np.full(n, np.nan)
        values[identified] = np.linalg.solve(a[identified], b[identified])[:, 0] @ np.asarray(signs)
        samples.extend(values)
    samples = np.asarray(samples)
    # Unidentified draws widen the interval rather than being discarded.
    def percentile(q, lower):
        a = np.sort(np.where(np.isnan(samples), -np.inf if lower else np.inf, samples))
        pos = q * (len(a) - 1)
        i, f = int(np.floor(pos)), pos % 1
        l, h = a[i], a[min(i + 1, len(a) - 1)]
        if f == 0 or l == h:
            return float(l)
        if not (np.isfinite(l) and np.isfinite(h)):
            return float(l if lower else h)
        return float(l + f * (h - l))
    return [percentile(.025, True), percentile(.975, False)], int(np.isnan(samples).sum())


def sudoku(width, intervals):
    d = read_npz(f"sudoku_{width}.npz")
    cond = list(d["condition"])
    j = {c: cond.index(c) for c in cond}
    partners = partner_index(d["puzzle"], d["direction"])
    assert len(np.intersect1d(d["puzzle"], d["discovery_puzzles"])) == 0
    u, readout = d["frozen_basis"], d["readout"]
    assert u.shape == (width, width // 8)
    assert np.allclose(u.T @ u, np.eye(width // 8), atol=1e-8, rtol=0)
    assert np.max(np.abs(u.T @ (readout / np.linalg.norm(readout)))) < 1e-8
    assert np.array_equal(d["solution"], d["solution"][partners])
    shared_wrong = ((d["initial_grid"] != d["solution"]) &
                    (d["initial_grid"][partners] != d["solution"]))
    assert (shared_wrong.sum(1) >= 12).all()
    masks = np.unpackbits(d["correction_masks"], axis=-1, count=81, bitorder="little").astype(bool)
    assert np.array_equal(masks, masks[partners])
    assert not (masks & ~shared_wrong[:, None, None]).any()
    sizes = np.maximum(1, np.rint((shared_wrong.sum(1) - 4)[:, None] * [.25, .5, .75])).astype(int)
    assert np.array_equal(masks.sum(-1), np.broadcast_to(sizes[:, :, None], masks.shape[:-1]))
    eval_mask = np.zeros_like(shared_wrong)
    np.put_along_axis(eval_mask, d["evaluation_cells"].astype(int), True, 1)
    assert not (masks & eval_mask[:, None, None]).any()
    assert (np.take_along_axis(shared_wrong, d["evaluation_cells"].astype(int), 1)).all()
    targets = np.take_along_axis(d["solution"], d["evaluation_cells"].astype(int), 1)
    assert np.array_equal(targets, d["target_digits"])
    y = (d["evaluation_digits"] == targets[:, None, None, None]).mean(-1)
    c = centered(y)
    x = design(c, j["intact"], partners)
    groups = np.repeat(d["puzzle"], 12)
    dep = lambda a, b: (c[:, j[a]] - c[:, j[b]]).ravel()
    out = {"eligible_pairs": len(np.unique(d["puzzle"])),
           "beta": {k: beta(x, dep(k, "intact")) for k in cond if k != "intact"},
           "contrasts": {}}
    full, compact, total = dep("full", "full_random"), dep("lead", "lead_ctrl"), dep("full", "comb_ctrl")
    contrasts = [("S", [full], [1], 1), ("E_L", [compact], [1], 3),
                 ("E_total", [total], [1], 5), ("half_L", [compact, total], [1, -.5], 6),
                 ("direct_full_minus_L", [dep("full", "lead")], [1], 8)]
    for name, ys, signs, suffix in contrasts:
        row = {"estimate": sum(s * beta(x, yy) for s, yy in zip(signs, ys))}
        if intervals:
            row["interval"], unidentified = clustered_interval(x, ys, groups, signs, [20261013, 27, width, suffix], 2000)
            assert unidentified == 0
        out["contrasts"][name] = row
    return out


def disruption(width):
    d = read_npz(f"disruption_{width}.npz")
    f = np.unpackbits(d["exact_bits"], axis=-1, count=int(d["iterations"]), bitorder="little").astype(bool)
    assert f.shape == (4, 256, 16) and len(np.unique(d["puzzle"])) == 256
    initial = f[0, :, 0]
    assert np.array_equal(f[:, :, 0], np.broadcast_to(initial, (4, 256)))
    assert not (initial & ~f[3, :, -1]).any()
    if width == 192:
        lost = initial & ~f[2].all(1)
        assert (~f[2, lost, 1]).all() and f[2, lost, 2:].all()
    return {"endpoint_correct": f[:, :, -1].sum(1).tolist(),
            "initially_correct": int(initial.sum()),
            "initially_correct_any_loss_once_before_2": int((initial & ~f[2].all(1)).sum()),
            "initially_correct_endpoint_loss_once_before_2": int((initial & ~f[2, :, -1]).sum())}


def arc(intervals):
    d = read_npz("arc.npz")
    cond = list(d["condition"])
    intact, full = cond.index("intact"), cond.index("full")
    controls = [cond.index(f"ctrl_j{i}") for i in range(4)]
    partner = partner_index(d["query"], d["direction"])
    assert len(np.unique(d["query"])) == 123 and len(np.unique(d["task"])) == 122
    eligible = (~d["screen_solved"].any(1)) & (d["screen_shared_errors"] >= 12)
    assert np.array_equal(np.sort(d["screen_query"][eligible]), np.unique(d["query"]))
    assert len(d["screen_query"]) == 370 and len(np.unique(d["screen_task"])) == 352
    assert np.array_equal(d["task"], d["task"][partner])
    assert (d["initial_evaluation_tokens"] != d["target_tokens"]).all()
    masks = np.unpackbits(d["correction_masks"], axis=-1, count=900, bitorder="little").astype(bool)
    assert np.array_equal(masks, masks[partner])
    counts = dict(zip(d["screen_query"], d["screen_shared_errors"]))
    remaining = np.array([counts[q] - 4 for q in d["query"]])
    sizes = np.maximum(1, np.rint(remaining[:, None] * [.25, .5, .75])).astype(int)
    assert np.array_equal(masks.sum(-1), np.broadcast_to(sizes[:, :, None], masks.shape[:-1]))
    em = np.zeros((len(partner), 900), dtype=bool)
    np.put_along_axis(em, d["evaluation_tokens"].astype(int), True, 1)
    assert not (masks & em[:, None, None]).any()
    # Cast the original float32 logits to float64 before subtracting, matching
    # the registered reader. Averaging controls comes AFTER computing outcomes.
    logits = d["target_alternative_logits"].astype(np.float64)
    margin = (logits[..., 0] - logits[..., 1]).mean(-1)
    correctness = d["evaluation_correct"].mean(-1)
    cm = centered(margin)
    scales = np.empty(len(partner))
    for q in np.unique(d["query"]):
        rows = d["query"] == q
        scales[rows] = np.sqrt(np.mean(cm[rows, intact] ** 2))
    assert (scales >= .01).all()
    groups = np.repeat(d["task"], 12)
    out = {}
    for mi, (name, y) in enumerate((("margin_std", margin / scales[:, None, None, None]),
                                    ("correct", correctness), ("margin", margin))):
        c = centered(y)
        x = design(c, intact, partner)
        yf = (c[:, full] - c[:, intact]).ravel()
        yc = (centered(y[:, controls].mean(1)) - c[:, intact]).ravel()
        bf, bc = beta(x, yf), beta(x, yc)
        row = {"beta_full": bf, "beta_ctrl": bc, "diff": bf - bc}
        if intervals:
            row["ci_full"], n_full = clustered_interval(x, [yf], groups, [1], [20261016, 31, mi, 1, 1], 20000)
            row["ci_diff"], n_diff = clustered_interval(x, [yf, yc], groups, [1, -1], [20261016, 31, mi, 1, 2], 20000)
            row["ci_ctrl"], n_ctrl = clustered_interval(x, [yc], groups, [1], [20261016, 31, mi, 1, 3], 20000)
            assert n_ctrl == 0
            row["unidentified"] = {"full": n_full, "diff": n_diff}
        out[name + "|k1"] = row
        if mi == 0:
            tasks = np.unique(groups)
            bf_omit = np.array([beta(x[groups != t], yf[groups != t]) for t in tasks])
            diff_omit = bf_omit - np.array([beta(x[groups != t], yc[groups != t]) for t in tasks])
            contribution = (diff_omit - diff_omit.mean()) ** 2
            selected = str(tasks[np.argmax(contribution)])
            use = groups != selected
            rr = {"task": selected, "beta_full": beta(x[use], yf[use]),
                  "diff": beta(x[use], yf[use]) - beta(x[use], yc[use])}
            if intervals:
                base = [20261016, 31, 0, 50, len("outcome_influence")]
                rr["ci_full"], _ = clustered_interval(x[use], [yf[use]], groups[use], [1], base, 20000)
                rr["ci_diff"], _ = clustered_interval(x[use], [yf[use], yc[use]], groups[use], [1, -1], base + [1], 20000)
                rr["survives"] = bool(rr["ci_full"][0] > 0 and rr["ci_diff"][0] > 0)
            out["selected_task_omission"] = {"selected_task": selected,
                "selected_share": float(contribution.max() / contribution.sum()),
                "loto_full": [float(bf_omit.min()), float(bf_omit.max())],
                "loto_diff": [float(diff_omit.min()), float(diff_omit.max())], "outcome_influence": rr}
    return out


def compare(actual, expected, path="", quick=False):
    if isinstance(expected, dict):
        for key, value in expected.items():
            if quick and (key.startswith("ci_") or key in {"interval", "unidentified", "survives"}):
                continue
            assert key in actual, f"Missing {path}/{key}"
            compare(actual[key], value, path + "/" + key, quick)
    elif isinstance(expected, (list, int, float)) and not isinstance(expected, bool):
        assert np.allclose(actual, expected, rtol=0, atol=1e-9), f"{path}: {actual} != {expected}"
    else:
        assert actual == expected, f"{path}: {actual} != {expected}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare with archived table source values; write only when --output is given")
    parser.add_argument("--quick", action="store_true", help="point estimates and structural checks only; omit bootstrap intervals")
    parser.add_argument("--output", type=Path, help="write JSON to this path (relative paths are resolved from the package root)")
    args = parser.parse_args()
    results = {"sudoku": {}, "disruption": {}, "arc": {}}
    for width in (192, 256):
        results["sudoku"][str(width)] = sudoku(width, not args.quick)
        print(f"Sudoku transfer {width}: coefficients and {'points' if args.quick else '2,000-draw intervals'} recounted", flush=True)
    for width in (128, 192, 256):
        results["disruption"][str(width)] = disruption(width)
    print("One-time disruption: all four arms, 256 puzzles and 16 iterations recounted", flush=True)
    results["arc"] = arc(not args.quick)
    compare(results, json.loads((DATA / "reference_results.json").read_text()), quick=args.quick)
    if args.output is not None or not args.check:
        output = ROOT / (args.output if args.output is not None else Path("outputs/response_transfer.json"))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(f"Wrote {output.relative_to(ROOT) if output.is_relative_to(ROOT) else output}")
    print("PASS: Tables 19, 20 and 30 agree with independently recounted observations" +
          (" (bootstrap intervals skipped)" if args.quick else "; original-seed intervals reproduced"))


if __name__ == "__main__":
    main()
