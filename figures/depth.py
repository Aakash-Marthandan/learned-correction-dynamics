"""Figure 6: paired accuracy differences across depth in the matched width-192 training runs.

    python figures/depth.py outputs/figures/depth.pdf
The plotted values are the reference depth gaps in evidence/training_runs/reference_results.json;
python -m reproduce training_runs recomputes them from the per-puzzle flags.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(curves, output):
    ink, slate = "#192834", "#566979"
    plt.rcParams.update({
        "font.family": "STIXGeneral", "font.size": 9, "pdf.fonttype": 42,
        "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": slate,
        "ytick.color": ink, "xtick.color": ink, "axes.linewidth": 0.65,
    })
    fig = plt.figure(figsize=(6.2, 2.03))
    ax = fig.add_axes([0.126, 0.20, 0.737, 0.76])
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xscale("log", base=2)
    ax.set(xlim=(0.95, 65), ylim=(-6.05, 4.0))
    ticks = [1, 2, 4, 8, 16, 32, 64]
    ax.set_xticks(ticks, labels=ticks)
    ax.set_yticks([-6, -4, -2, 0, 2, 4], labels=["−6", "−4", "−2", "0", "+2", "+4"])
    ax.tick_params(length=2.5, width=0.6)
    ax.set_xlabel("Outer iteration (log scale)", labelpad=3)
    ax.set_ylabel("Two-state minus one-state\naccuracy (percentage points)", labelpad=4)
    ax.axhline(0, color=slate, lw=0.72)
    ax.axvline(16, ls=(0, (2.2, 2.2)), color=slate, lw=0.8)
    ax.annotate("Training limit", (16, -4.9), xytext=(4, 0),
                textcoords="offset points", color=slate, va="center")

    for key, name, color, style, shape in [
        ("no_dropout", "No dropout", "#254D69", "-", "o"),
        ("dropout", "Dropout 0.2", "#257B75", "--", "D"),
    ]:
        series = curves[key]
        gap = series["two_minus_one_pp"]
        first = series["first_two_state_lead_depth"]
        if len(gap) != 64 or min(gap) < -6 or max(gap) > 4:
            raise ValueError("Review axes for the updated depth curves.")
        ax.plot(range(1, 65), gap, ls=style, lw=1.5, color=color)
        location = (first, gap[first - 1])
        ax.plot(*location, shape, ms=4.3, color=color)
        offset, horizontal, vertical = (
            ((-4, 3), "right", "bottom") if key == "no_dropout"
            else ((4, -5), "left", "top")
        )
        ax.annotate(f"Iteration {first}", location, xytext=offset,
                    textcoords="offset points", va=vertical, ha=horizontal,
                    color=color, size=8.5)
        ax.annotate(name, (64, gap[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", color=color)

    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path,
                        default=Path(__file__).resolve().parents[1] / "evidence/training_runs/reference_results.json")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(args.reference.read_text())
    plot(results["factorial"]["depth_gaps"], args.output)
