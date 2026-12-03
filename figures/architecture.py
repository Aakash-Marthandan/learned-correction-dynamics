"""Figure 1: the two-state Sudoku attention schematic.

    python figures/architecture.py outputs/figures/architecture.pdf
"""
import argparse
from math import cos, pi, sin
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle


INK = "#192834"
TEAL = "#1E726E"
BLUE = "#254D69"
GRAY = "#566979"
GRID = "#B3C2CC"
LIGHT = "#EDF3F7"
OCHRE = "#914812"
CREAM = "#FBEDDE"


def label(ax, x, y, text, size=9, color=INK, align="center", **style):
    ax.text(x, y, text, ha=align, va="center", size=size, color=color, **style)


def arrow(ax, x, y, to_x, to_y, start=0, end=0, color=BLUE):
    ax.annotate("", (to_x, to_y), (x, y), zorder=2,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=7,
                                color=color, lw=0.8, shrinkA=start, shrinkB=end))


def target(ax, x, y, size):
    # The same square in both views marks candidate 7 at row 5, column 5.
    ax.add_patch(Rectangle((x - size / 2, y - size / 2), size, size,
                           fc=TEAL, ec="none", zorder=3))
    label(ax, x, y, "7", min(10, size), color="white", weight="bold", zorder=4)


def spatial(ax, x, y):
    step = 9
    radius = 4.5 * step
    ax.add_patch(Rectangle((x - radius, y - radius), 2 * radius, 2 * radius,
                           fc=LIGHT, ec="none", zorder=-1))
    for i in range(10):
        offset = step * i - radius
        width = 0.75 if i % 3 == 0 else 0.4
        color = GRAY if i % 3 == 0 else GRID
        ax.plot([x + offset] * 2, [y - radius, y + radius],
                lw=width, color=color, zorder=0)
        ax.plot([x - radius, x + radius], [y + offset] * 2,
                lw=width, color=color, zorder=0)

    # Representative edges include non-peers. Attention is dense over cells.
    for dx, dy in [(-4, 0), (0, 4), (-2, -3), (3, -3), (4, 2)]:
        sx, sy = x + dx * step, y + dy * step
        ax.add_patch(Rectangle((sx - 2.85, sy - 2.85), 5.7, 5.7,
                               ec="none", fc=BLUE))
        arrow(ax, sx, sy, x, y, 2.5, 7)
    target(ax, x, y, step)


def cross_field(ax, x, y):
    # A magnified view of one cell. The mask excludes the target itself.
    ax.add_patch(Rectangle((x - 40.5, y - 40.5), 81, 81,
                           ec=TEAL, fc="white", lw=0.9, zorder=0))
    for i, digit in enumerate([1, 2, 3, 4, 5, 6, 8, 9]):
        angle = -pi/2 + i * pi/4
        sx, sy = x + 30 * cos(angle), y + 30 * sin(angle)
        ax.add_patch(Circle((sx, sy), 7, ec=OCHRE, fc=CREAM, lw=0.65))
        label(ax, sx, sy, str(digit), color=OCHRE)
        arrow(ax, sx, sy, x, y, 7.2, 9 if i % 2 == 0 else 11, color=OCHRE)
    target(ax, x, y, 13)


def schedule(ax):
    # Each node is an application of the same update. The
    # slow state is held fixed while the six fast updates run.
    fast_y, slow_y = 72, 98
    steps = range(309, 425, 23)
    label(ax, 288, fast_y, r"Fast $l_0$", align="right")
    label(ax, 288, slow_y, r"Slow $h$", align="right")
    label(ax, 363, 43, r"Slow state $h$ + puzzle embedding $e_\theta(x)$")
    ax.plot([steps[0], steps[-1]], [52, 52], lw=0.75, color=BLUE)
    arrow(ax, 291, fast_y, steps[0], fast_y, end=7.5)
    for i, x in enumerate(steps):
        arrow(ax, x, 52, x, fast_y, end=7.5)
        if i:
            arrow(ax, steps[i - 1], fast_y, x, fast_y, 7, 7.5)
        ax.add_patch(Circle((x, fast_y), 6.8, fc=LIGHT, ec=BLUE, lw=0.7))
        label(ax, x, fast_y, f"$l_{i + 1}$", color=BLUE)
    last = steps[-1]
    arrow(ax, last, fast_y, last, slow_y, 7, 7.5)
    arrow(ax, 291, slow_y, last, slow_y, end=7.5, color=TEAL)
    label(ax, 351, 90, "Held fixed", 8.5, TEAL)
    ax.add_patch(Circle((last, slow_y), 6.8, fc=TEAL, ec=TEAL))
    label(ax, last, slow_y, "$h^\\prime$", color="white")
    label(ax, 343, 116, r"Read each digit score from $h^\prime$ after cycle 3.")


def draw(output):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "pdf.fonttype": 42})
    # Design coordinates are points. The manuscript scales this to 5.5 inches.
    width, height = 446.4, 147
    fig = plt.figure(figsize=(width/72, height/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    for x in (118, 244):
        ax.plot([x, x], [6, 140], color=GRID, lw=0.55)
    for left, center, title, scope, operation in [
        (6, 58, "a   Spatial attention", "All 81 cells, same digit",
         "Block selected links"),
        (127, 181, "b   Cross-field attention", "Eight other digits, same cell",
         "Replay incoming messages"),
        (254, 343, "c   Fast and slow updates", "Three cycles per outer iteration",
         r"Transfer slow features orthogonal to $v_\theta$"),
    ]:
        label(ax, left, 11, title, 10, weight="bold", align="left")
        label(ax, center, 27, scope, color=GRAY)
        label(ax, center, 136, operation, color=TEAL, style="italic")

    spatial(ax, 58, 80)
    cross_field(ax, 181, 80)
    schedule(ax)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    draw(args.output)
