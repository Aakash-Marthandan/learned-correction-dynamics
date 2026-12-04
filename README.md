# Learned Correction Dynamics in Recursive Reasoning Models

Code, model weights and per-puzzle records for the paper
**Learned Correction Dynamics in Recursive Reasoning Models**
by Aakash Marthandan (Graduate Center, City University of New York) and Anita Raja (Hunter College, City University of New York).

[![CI](https://github.com/Aakash-Marthandan/learned-correction-dynamics/actions/workflows/ci.yml/badge.svg)](https://github.com/Aakash-Marthandan/learned-correction-dynamics/actions/workflows/ci.yml)

[Manuscript (PDF)](docs/learned_correction_dynamics.pdf) · arXiv link forthcoming · Code license: MIT · Python ≥ 3.12

Recursive reasoning models apply a small network repeatedly to an evolving latent state. This
work studies what those iterations do on Sudoku-Extreme:

- how models correct errors;
- what makes a correction possible;
- when extra computation improves the returned answer.

The study combines trajectory analysis with controlled interventions on compact digit-field
solvers and on released models. The solvers combine SE-RRM's symbol-indexed representation and
attention with TRM's two-state recurrence. The released models are TRM, CGAR and EqR on
Sudoku-Extreme, a TRM on ARC-AGI-1, and FPRM.

With NumPy and SciPy you can recompute the estimates listed in the [paper map](docs/PAPER_MAP.md)
from saved observations. The map also identifies experiments you can rerun from weights.

## Results at a glance

All 422,786 Sudoku-Extreme test puzzles, 1,000 training puzzles, one fixed-start trajectory per
puzzle, and no voting or early stopping (paper, Table 1, panel A):

| Model | Parameters | 16 iterations | 64 iterations | GMACs per iteration |
|---|---:|---:|---:|---:|
| Attention 128 | 0.62M | 95.45% | 99.48% | 10.24 |
| **Attention 192** (mean of 3 training runs) | **1.06M** | 97.02% | **99.59%** | 17.22 |
| Attention 256 | 1.97M | 97.93% | 99.62% | 31.47 |
| MLP 192 (mean of 3 training runs) | 0.79M | 95.41% | 99.05% | 14.67 |
| SE-RRM (published accuracy) | 1.97M | 93.73% | 98.22% | 34.65 |

- The three Attention 192 runs reach 99.62%, 99.46% and 99.69% at depth 64.
- MACs are dense multiply-accumulates of inference arithmetic, counted with one convention for
  every model. They are not runtimes.
- Panel B of the same table lists published results obtained under other inference protocols.
  They are cited, not recomputed here.
- The paper reports, with full protocols, results on repair, communication, retained state,
  initialization, answer selection and ARC-AGI.

## Repository layout

```
src/recursive_reasoning/   models (digit-field cell, two-state loop), training, evaluation, measurement
configs/                   training recipes for the released models
checkpoints/               the six benchmark models (exported EMA weights, array-only .npz)
scripts/                   data preparation, training, evaluation, checkpoint selection, MAC counting,
                           release verification and downloads
reproduce/                 recounts from saved observations with python -m reproduce
experiments/               fresh-inference runs on our models and on released ARC models
figures/                   scripts for the figures added in the arXiv edition
adapters/                  code that loads released models (ARC TRM and FPRM; Sudoku TRM, CGAR and EqR)
evidence/                  saved per-puzzle observations, protocols and provenance
docs/                      paper map, reproduction guide, model identities, protocols, verification
tests/                     unit and regression tests
third_party/               upstream licenses and notices
```

[docs/PAPER_MAP.md](docs/PAPER_MAP.md) maps the experiments, tables and figures of the paper to its
evidence, recount and code.

## Quick start

**1. Recount the reported results** (NumPy and SciPy only; no model inference, GPU or network):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-recount.txt
python -m reproduce            # checks every file, then all 15 result families (about 2 minutes)
python -m reproduce --list     # families and the paper results they cover
```

**2. Evaluate a released model.** Install the full environment, prepare the public dataset and
run the evaluator:

```bash
pip install -r requirements.txt
# train.csv and test.csv from https://huggingface.co/datasets/sapientinc/sudoku-extreme, in data/
python scripts/prepare_data.py --train data/train.csv --test data/test.csv --seed 0 --k 1000 --n-val 64 \
  --out data/sudoku_extreme_seed0.npz
python scripts/make_monitor_set.py --npz data/sudoku_extreme_seed0.npz --train-csv data/train.csv \
  --out data/sudoku_extreme_seed0_mon512.npz
python scripts/check_data.py data/sudoku_extreme_seed0_mon512.npz
python scripts/evaluate.py --ckpt checkpoints/attention_192.npz --ema \
  --npz data/sudoku_extreme_seed0_mon512.npz --split test --t-total 64 --batch 128 --out outputs/attention_192_d64
```

**3. Train a recipe:**

```bash
python scripts/train.py --recipe configs/attention_192.json \
  --data data/sudoku_extreme_seed0_mon512.npz --out outputs/attention_192
python scripts/select_checkpoint.py outputs/attention_192 --key val_t16_ema --second-key val_t16 --tie earliest
```

**4. Rerun an experiment from the released weights.** For example, the natural-conflict test of
Section 4.2 (CPU, a few minutes):

```bash
python scripts/download_artifacts.py weights-seed-runs-and-factorial.zip  # includes seed 1
python experiments/natural_conflict/run.py     # checks every display and intervened digit
```

[docs/REPRODUCTION.md](docs/REPRODUCTION.md) covers the three levels of reproduction:

- recounting saved observations;
- running the released weights;
- retraining.

It also covers the diagnostics, the released-model adapters and their environments.

## Downloads

The checkout includes the six benchmark checkpoints and every input the recounts need. Two
optional sets are published as assets of the
[v1.0.0 release](https://github.com/Aakash-Marthandan/learned-correction-dynamics/releases/tag/v1.0.0).
`python scripts/download_artifacts.py` fetches them and checks every file against its recorded
SHA-256; add `--from DIRECTORY` to use local copies.

- **Additional weights:** 55 checkpoints behind reported results, listed in
  [docs/MODELS.md](docs/MODELS.md). They are:
  - Attention 192 seeds 1 and 2;
  - the two-state / one-state × dropout comparison;
  - the 38-checkpoint MLP 192 training series;
  - our TRM and earlier Attention 256 recipe runs;
  - the TRM-cell control;
  - MLP 384;
  - the two ConceptARC models.
- **Full archive:** the evidence package archived in September 2026, from which the
  original observations in `evidence/` were exported. It adds the raw attention logits, with its
  original tools for rechecking logit decoding and for bitwise replay of the attention
  diagnostics. The three files holding the full Sudoku-Extreme test split are withheld;
  `python scripts/restore_withheld.py --train-csv PATH/train.csv --test-csv PATH/test.csv`
  rebuilds them byte for byte from the public CSVs.

## Verification

Every recount is checked against reference values stored with the evidence. `MANIFEST.json`
records each file's size and SHA-256 and, where a file comes from the conference supplement or
the preprint's ancillary files, its origin there. Check them with
`python scripts/verify_release.py --strict`.

[docs/VERIFICATION.md](docs/VERIFICATION.md) records what was rerun for this release and what
was not. Briefly:

- The six benchmark checkpoints reproduce their depth-16 records on 128 test puzzles after the
  code reorganization. For converted EqR on CPU, depth-64 correctness agrees with the full-test
  run on 127 of 128 puzzles.
- The ARC runner reproduces the saved records on 32 fixed-start queries. The natural-conflict
  runner reproduces all screened displays and all 888 intervened endpoint digits.

## Citation

```bibtex
@unpublished{marthandan2026learned,
  title  = {Learned Correction Dynamics in Recursive Reasoning Models},
  author = {Marthandan, Aakash and Raja, Anita},
  year   = {2026},
  note   = {Manuscript}
}
```

`CITATION.cff` carries the same information for GitHub's citation button.

## License

Original code and weights are released under the [MIT license](LICENSE). Third-party code and
models used by the adapters keep their own licenses: see
[third_party/NOTICE.md](third_party/NOTICE.md). Released third-party weights are not
redistributed here. The adapters download them from their pinned public sources. The
Sudoku-Extreme dataset declares no license, so this release does not redistribute its splits:
the data scripts rebuild them from the public CSVs, and the evidence keeps only the puzzles each
experiment analysed. The manuscript in `docs/` is included for reference and is not covered by
the MIT license.
