# Figures

The scripts draw the architecture schematic and plot the paired depth differences from the saved evidence.
Each writes a PDF. Matplotlib is in `requirements.txt`.

```bash
python figures/architecture.py outputs/figures/architecture.pdf   # Figure 1
python figures/depth.py outputs/figures/depth.pdf                 # Figure 6
```

| Figure | Script | Values plotted | Recount |
|---|---|---|---|
| 1. Spatial and cross-field attention for one candidate digit, and the fast and slow updates | `architecture.py` | none (schematic) | — |
| 6. The two-state advantage across depth | `depth.py` | `factorial.depth_gaps` in `evidence/training_runs/reference_results.json` | `python -m reproduce training_runs` |

With Matplotlib 3.11.1, both scripts redraw figures whose renderings are pixel-identical to
the preprint PDFs (compared at 150 dpi); the PDF bytes can differ in their embedded font
subsets.

The values behind Figures 2–5, carried over from the conference revision, are
recounted by the families listed in [docs/PAPER_MAP.md](../docs/PAPER_MAP.md#figures).
