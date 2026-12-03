#!/usr/bin/env python3
"""Exploratory sensitivity checks of the Sudoku donor contrast (Appendix A.7).

Run from the repository root: python reproduce/transfer_sensitivity.py --check
Refits the full-transfer versus matched-random contrast with separate recipient slopes, then
restricts the original fit to identical digit swaps, resampling whole puzzles 10,000 times
(seed 20261203). Reads evidence/response_transfer/sudoku_{192,256}.npz. NumPy only; no
inference or fitting data are needed.
"""
if not __debug__:
    raise SystemExit("Run without -O or -OO: verification requires assertions.")


import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evidence/response_transfer"


def estimate(sums):
    dd, dr, rr, dy, ry = np.moveaxis(sums, -1, 0)
    slope = np.divide(dr, rr, where=rr > 0, out=np.zeros_like(dr))
    information = dd - slope * dr
    if np.any(information <= 1e-9 * dd):
        raise ValueError("Unidentified donor coefficient")
    return (dy - slope * ry) / information


def analyze(data, *, equal_swaps=False, separate_gains=False):
    conditions = data["condition"].tolist()
    response = (data["evaluation_digits"] ==
                data["target_digits"][:, None, None, None, :]).mean(axis=-1)
    intact = response[:, conditions.index("intact")]
    difference = response[:, conditions.index("full")] - response[:, conditions.index("full_random")]
    masks = np.unpackbits(data["correction_masks"], axis=-1, count=81, bitorder="little").astype(bool)
    stats = []
    doses, draws = 0, 0
    for puzzle in np.unique(data["puzzle"]):
        first, second = np.flatnonzero(data["puzzle"] == puzzle)
        assert set(data["direction"][[first, second]]) == {0, 1}
        for key in ("solution", "evaluation_cells", "target_digits", "correction_masks"):
            assert np.array_equal(data[key][first], data[key][second])
        mismatches = data["initial_grid"][first] != data["initial_grid"][second]
        totals = np.zeros(5)
        included = False
        for dose, edits in enumerate(masks[first]):
            keep = ~(edits & mismatches).any(axis=-1) if equal_swaps else np.ones(len(edits), bool)
            if keep.sum() < 2:
                continue
            included = True
            doses += 1
            draws += int(keep.sum())
            for rec, don in ((first, second), (second, first)):
                d = intact[don, dose, keep]
                r = intact[rec, dose, keep]
                y = difference[rec, dose, keep]
                d, r, y = d - d.mean(), r - r.mean(), y - y.mean()
                if separate_gains:
                    # Project out the recipient separately in each block.
                    # Projection is linear, so this allows a separate slope
                    # in each arm even when y is their difference.
                    if r @ r > 0:
                        d -= r * ((d @ r) / (r @ r))
                        y -= r * ((y @ r) / (r @ r))
                    r = np.zeros_like(r)
                totals += (d @ d, d @ r, r @ r, d @ y, r @ y)
        if included:
            stats.append(totals)

    stats = np.asarray(stats)
    point = estimate(stats.sum(axis=0))
    rng = np.random.default_rng(20261203)
    samples = []
    for _ in range(20):
        # Resample retained puzzles with both directions and all their masks.
        ids = rng.integers(len(stats), size=(500, len(stats)))
        samples.extend(estimate(stats[ids].sum(axis=1)))
    return {
        "puzzles": len(stats),
        "puzzle_doses": doses,
        "mask_draws_before_counting_directions": draws,
        "full_minus_random": float(point),
        "interval_95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def same(actual, expected, label):
    if isinstance(expected, dict):
        assert set(actual) == set(expected), label
        for key, value in expected.items():
            same(actual[key], value, f"{label}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), label
        for k, (a, e) in enumerate(zip(actual, expected)):
            same(a, e, f"{label}[{k}]")
    elif isinstance(expected, float):
        assert abs(actual - expected) <= 1e-12 * max(1.0, abs(expected)), (label, actual, expected)
    else:
        assert actual == expected, (label, actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="compare with evidence/response_transfer/sensitivity_reference.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/transfer_sensitivity.json")
    args = parser.parse_args()
    results = {}
    for width in (192, 256):
        with np.load(DATA / f"sudoku_{width}.npz", allow_pickle=False) as archive:
            data = dict(archive)
        results[str(width)] = {
            "separate_recipient_gains": analyze(data, separate_gains=True),
            "equal_digit_swaps": analyze(data, equal_swaps=True),
        }
    if args.check:
        same(results, json.loads((DATA / "sensitivity_reference.json").read_text()), "transfer_sensitivity")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n")
    for width, rows in results.items():
        for name, row in rows.items():
            low, high = row["interval_95"]
            print(f"width {width} {name}: {row['full_minus_random']:+.3f} [{low:+.3f}, {high:+.3f}] "
                  f"({row['puzzles']} puzzles, {row['mask_draws_before_counting_directions']} masks)")
    print("PASS: both exploratory sensitivity checks recounted at widths 192 and 256")


if __name__ == "__main__":
    main()
