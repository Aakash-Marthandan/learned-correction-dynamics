#!/usr/bin/env python3
"""Recount the MLP 192 initialization series and the one-step swap tests (Section 5, A.3.4, A.11).

Run from the repository root: python reproduce/initialization_series.py --check
Counts, for each of the 38 checkpoints of one training run on the same 128 validation puzzles,
the endpoints of the fixed, independent-Gaussian, shared-Gaussian, broadcast and supplied-answer
starts; the outcomes and fresh draws at 94,000 updates; and both directions of the swap of
readout-invisible slow features at 90,000, 94,000 and 114,000 updates, with sham and stable
controls; and the iteration at which each imminent loss of a shared correct grid occurs (Section
5.1). Reads evidence/initialization/ and evidence/initialization_and_stopping/. NumPy only.
"""
if not __debug__:
    raise SystemExit("Run without -O or -OO: verification requires assertions.")

from pathlib import Path
import argparse
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SERIES = ROOT / "evidence/initialization"
DATA = ROOT / "evidence/initialization_and_stopping"
# Names of the starts in the archived records: fixed pair, an independent Gaussian pair per
# puzzle, puzzle 0's pair shared by every puzzle, broadcast feature vectors, supplied answer.
ARCHIVED = {"fixed": "cold", "independent": "ri", "shared": "rifix", "broadcast": "sym", "answer": "anchor"}


def build_records():
    """Assemble the arrays used below from the archived per-checkpoint records."""
    records, idx = {}, None
    for start, name in ARCHIVED.items():
        steps, flags = [], []
        for path in sorted(SERIES.glob("s*.npz")):
            with np.load(path, allow_pickle=False) as d:
                idx = d["idx"] if idx is None else idx
                np.testing.assert_array_equal(d["idx"], idx)
                if f"{name}_ex" in d:
                    steps.append(int(path.stem[1:]))
                    flags.append(d[f"{name}_ex"].astype(bool))
        records[f"{start}_steps"] = np.array(steps)
        records[start] = np.stack(flags)
    records["idx"] = idx
    with np.load(SERIES / "s094000.npz", allow_pickle=False) as d:
        records["answer_residual_94000"] = d["anchor_res"]
    with np.load(DATA / "starts_94000.npz", allow_pickle=False) as d:
        np.testing.assert_array_equal(d["idx"], idx)
        np.testing.assert_array_equal(d["cold_ex"], records["fixed"][list(records["fixed_steps"]).index(94000)])
        for start, name in (("independent", "ri"), ("shared", "rifix")):
            records[f"{start}_draws_94000"] = np.stack([d[f"{name}_new_{k}_ex"] for k in range(1, 9)])
    for step in (90000, 94000, 114000):
        with np.load(DATA / f"swaps_{step}.npz", allow_pickle=False) as d:
            records[f"fixed_from_gaussian_{step}"] = d["ex_F_from_perpG"]
            records[f"gaussian_from_fixed_{step}"] = d["ex_G_from_perpF"]
            records[f"fixed_sham_{step}"] = d["ex_F_from_sham"]
    return records


STARTS = tuple(ARCHIVED)


def summarize(exact):
    ever = exact.any(axis=0)
    lost = (exact[:-1] & ~exact[1:]).any(axis=0)
    return {
        "first": int(exact[0].sum()),
        "endpoint": int(exact[-1].sum()),
        "ever": int(ever.sum()),
        "any_loss": int(lost.sum()),
        "terminal_loss": int((ever & ~exact[-1]).sum()),
    }


def count_swaps(records, series, step):
    fixed = series[step]["fixed"]
    gaussian = series[step]["independent"]
    at_risk = fixed[:-1] & gaussian[:-1] & gaussian[1:]
    losses = at_risk & ~fixed[1:]
    stable = at_risk & fixed[1:]
    stable[:, losses.any(axis=0)] = False
    result = {}
    for group, eligible in (("imminent_loss", losses), ("stable", stable)):
        ids = np.flatnonzero(eligible.any(axis=0))
        # Row zero of the eligibility array describes the move from update 1 to 2.
        when = eligible[:, ids].argmax(axis=0) + 1
        panel = (when, ids)
        np.testing.assert_array_equal(records[f"fixed_sham_{step}"][panel], fixed[panel])
        result[group] = {
            "puzzles": len(ids),
            "fixed_recipient_correct": int(records[f"fixed_from_gaussian_{step}"][panel].sum()),
            "gaussian_recipient_incorrect": int((~records[f"gaussian_from_fixed_{step}"][panel]).sum()),
        }
    return result


def loss_iterations(records, steps=(90000, 94000, 114000)):
    """One-based iteration at which the fixed start loses a correct grid it shared with the
    independent Gaussian start, for each imminent-loss puzzle of count_swaps (Section 5.1)."""
    series = {}
    for start in ("fixed", "independent"):
        for step, exact in zip(records[f"{start}_steps"], records[start]):
            series.setdefault(int(step), {})[start] = exact
    out = {}
    for step in steps:
        fixed, gaussian = series[step]["fixed"], series[step]["independent"]
        losses = fixed[:-1] & gaussian[:-1] & gaussian[1:] & ~fixed[1:]
        ids = np.flatnonzero(losses.any(axis=0))
        # Row r describes the move from iteration r + 1 to r + 2 (one-based); take the earliest.
        when = losses[:, ids].argmax(axis=0) + 2
        values, counts = np.unique(when, return_counts=True)
        out[str(step)] = {"puzzles": int(len(ids)),
                          "by_iteration": {str(int(v)): int(c) for v, c in zip(values, counts)}}
    return out


def recount(records):
    series = {}
    for start in STARTS:
        for step, exact in zip(records[f"{start}_steps"], records[start]):
            series.setdefault(int(step), {})[start] = exact
    rows = {}
    for step, starts in series.items():
        row = {start: int(exact[-1].sum()) for start, exact in starts.items()}
        row["fixed_terminal_loss"] = summarize(starts["fixed"])["terminal_loss"]
        if "answer" in starts:
            row["answer_correct_every_step"] = int(starts["answer"].all(axis=0).sum())
        rows[str(step)] = row
    late = [step for step in series if step > 50000]
    minimum = min(rows[str(step)]["fixed"] for step in late)

    selected = series[94000]
    fixed = selected["fixed"]
    fresh = {}
    overlaps = {}
    for start in ("independent", "shared"):
        correct = selected[start][-1]
        overlaps[start] = {
            "fixed_endpoint": int((correct & fixed[-1]).sum()),
            "fixed_terminal_loss": int((correct & fixed.any(0) & ~fixed[-1]).sum()),
            "fixed_never_reached": int((correct & ~fixed.any(0)).sum()),
        }
        draws = records[f"{start}_draws_94000"]
        fresh[start] = {
            "endpoint": draws[:, -1].sum(axis=1).tolist(),
            "preserves_all_fixed_successes": bool(draws[:, -1, fixed[-1]].all()),
            "any_loss": bool((draws[:, :-1] & ~draws[:, 1:]).any()),
        }
    return {
        "series": rows,
        "post_budget_checkpoints": len(late),
        "post_budget_minimizers": [step for step in late if rows[str(step)]["fixed"] == minimum],
        "outcomes_94000": {name: summarize(x) for name, x in selected.items()},
        "endpoint_overlaps_94000": overlaps,
        "both_gaussian_starts_correct": int((selected["independent"][-1] & selected["shared"][-1]).sum()),
        "puzzle_1_correct_at": {name: (np.flatnonzero(x[:, 1]) + 1).tolist()
                                for name, x in selected.items()},
        "median_answer_residual_94000": float(np.median(records["answer_residual_94000"])),
        "fresh_draws_94000": fresh,
        "swaps": {str(step): count_swaps(records, series, step) for step in (90000, 94000, 114000)},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="compare with evidence/initialization_and_stopping/series_reference.json")
    ap.add_argument("--output", type=Path, default=ROOT / "outputs/initialization_series.json")
    args = ap.parse_args()
    records = build_records()
    results = recount(records)
    results = json.loads(json.dumps(results))  # normalize integer keys and tuples
    timing = loss_iterations(records)
    if args.check:
        expected = json.loads((DATA / "series_reference.json").read_text())
        assert results == expected, "Counts differ from the reference results"
        expected = json.loads((DATA / "loss_iterations_reference.json").read_text())
        assert timing == expected, "Loss iterations differ from the reference results"
    results["loss_iterations"] = timing
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    row = results["series"]["94000"]
    print(f"94,000 updates: fixed {row['fixed']}, independent {row['independent']}, shared {row['shared']} "
          f"of 128; {results['outcomes_94000']['fixed']['ever']} fixed-start visits, "
          f"{row['fixed_terminal_loss']} later lost")
    loss = timing["94000"]["by_iteration"]
    print(f"94,000 updates: the {timing['94000']['puzzles']} losses after a shared correct grid fall "
          f"at iterations {min(map(int, loss))} to {max(map(int, loss))}, {loss.get('3', 0)} of them at iteration 3")
    print("PASS: initialization series, fresh draws and swap tests recounted")


if __name__ == "__main__":
    main()
