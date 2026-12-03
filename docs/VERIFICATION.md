# Verification

This page lists what was checked for this release, and what was not rerun.

## Files and provenance

- **The manifest.** `python scripts/verify_release.py` checks every file against `MANIFEST.json`,
  which records each file's size and SHA-256.
- **Origins.** Where a file comes from the code supplement reviewed with the paper, the manifest
  also records its path and hash there. Unchanged files are also checked against that
  supplement's own manifest (`evidence/provenance/reviewed_supplement_manifest.json`), and files
  that moved are mapped in `evidence/provenance/reviewed_paths.json`. Where a file comes from the
  arXiv edition's ancillary files, the manifest records that origin, checked against
  `evidence/provenance/arxiv_ancillary_manifest.json`. Of the evidence files carried over from the
  reviewed supplement, 844 are byte-identical; the other 8 are guides, reference values
  and one path map updated for this release. The split questions were removed (see below).
- **Release hygiene.** The release was scanned for:
  - machine-specific absolute paths;
  - credentials;
  - symbolic links;
  - files over GitHub's size limit;
  - research-only references;
  - personal or machine metadata, including string fields inside every `.npz` file;
  - dataset content. The complete Sudoku-Extreme splits are not redistributed: the split
    questions were replaced by the audit on locally prepared data, and the full archive withholds
    the three files that hold the full test split.

## Recounts

`python -m reproduce` runs all 15 families. The mapped counts, rates and intervals are recomputed
from saved observations and compared with stored reference values. Each family fails on any
difference.

The recounts pass in a fresh environment with only NumPy and SciPy (no JAX), and in continuous
integration on Linux (x86-64) and macOS with Python 3.12.

The outputs of the readers carried over from the reviewed supplement equal its outputs:

| Readers | Comparison |
|---|---|
| 10 | Byte-identical |
| 2 | Differ only in bookkeeping fields: the number of files the release verifier checked, and one recount script's hash of its own source |
| 1 (`training_runs`) | Every earlier value unchanged; adds the arXiv edition's depth comparison (Figure 6) and first-iteration counts |

## Alignment with the arXiv edition

The repository was checked against the December 2026 preprint.

- **New analyses.** Eight readers cover results that the preprint adds to the conference
  revision: natural conflicts (Table 21), the three-run first-valid caps (Table 28), the restart-selection bounds,
  the transfer sensitivity checks, the paired replay outcomes, ARC query coverage, the MLP
  initialization series, and the registered width-128 cooperation follow-up in A.9.
- **Agreement with the paper's own ancillary readers.** Where the two packages overlap, the
  repository reproduces the corresponding reader distributed with the arXiv source: the natural-conflict, ARC and
  initialization references are the preprint ones; the sensitivity output is identical; the
  selection, first-valid and replay values equal the printed ones. The initialization arrays
  rebuilt here from the archived records equal the preprint arrays element for element. The
  cooperation follow-up reproduces the registered report at all four horizons.
- **Shared data.** Where the arXiv ancillary files repeat data already here (the transfer,
  replay and training observations), the files are byte-identical. The published restart bank
  equals `evidence/selection/trm_baseline.npz` array for array, including every float16 residual.
- **Final edits.** The preprint's final edits state four further results, and the recounts cover
  them: the common-evaluator gaps in §3 (`extended_controls`), the iterations of the 60 losses
  after a shared correct grid in §5.1 (`initialization_and_stopping`), the task-ID reassignment
  count in A.4 (`arc_followups`) and the equal-puzzle weighting of the width-128 follow-up in
  A.9 (`messages_and_cooperation`). The first ARC transfer test in A.13 is described from its
  records; the recount covers the prespecified repeat.
- **Numbering.** Documentation, family descriptions and checkpoint records follow the arXiv
  edition; [PAPER_MAP.md](PAPER_MAP.md) gives the concordance with the conference revision.

## Tests

All 61 tests pass, locally and in continuous integration on Linux:

- the 34 original tests (digit equivariance, parameter counts, losses, data preparation,
  evaluation synchronization, per-puzzle random draws, interrupted and resumed evaluation,
  finite-event definitions, conflict definitions, exact-count corruption, split symmetry);
- 13 tests for one-state recurrence and training-only dropout, including bit-exact checks
  against independent copies of the original loop;
- 7 tests of the weight format: every released file re-encodes to identical metadata and arrays;
- 7 tests of parameter counts: the totals of the six benchmark models and the width-128 breakdown
  reported in Section 2.

## Models

| Check | Result |
|---|---|
| **Released checkpoints.** Each of the six exported EMA checkpoints regenerated from its training checkpoint | Identical metadata text and arrays |
| **Additional weights.** 55 checkpoints, each with its source checked against its recorded SHA-256 and read back with the release loader | Equal bit for bit to the source's EMA parameters (raw parameters for the two ConceptARC models) |
| **Reorganized code.** Per-puzzle depth-16 records of the six checkpoints on 128 test puzzles, before and after the release's reorganization and the one-state / dropout port | Identical |
| **Factorial models.** All four width-192 arms: research code on the training checkpoint vs. release code on the exported weights, on 64 test puzzles at depth 16 (CPU, batch 64) | Identical in all 12 record arrays |
| **Recipes.** Every recipe in `configs/`, smoke-trained for three updates (including one-state and dropout training) | Trains; recorded configurations include the two new options only when set |
| **Data builders.** `scripts/prepare_data.py`, `make_monitor_set.py` and `make_validation_pool.py` on the public CSVs | Rebuild every array of the three prepared datasets used in the paper exactly; only the `meta` string, which records the input paths, differs. `check_data.py` confirms the recorded split hashes |
| **Split audit.** `scripts/audit_split_symmetry.py --check` on the rebuilt data | Reproduces `split_symmetry.json`: 14,516, 5,578 and 11 signature candidates and no equivalent pairs (about two minutes) |
| **Withheld archive files.** `scripts/restore_withheld.py` on the public CSVs, into the extracted archive | All three files rebuilt byte for byte; the archive's `tools/verify_release.py` then verifies all 871 files, and its full-logit recount (`tools/reproduce_attention.py`) matches the original records |

## Released models and adapters

These checks ran in a fresh environment built from `requirements.txt` and `requirements-arc.txt`
(Python 3.14, PyTorch 2.14.0).

| Check | Result |
|---|---|
| **Sudoku conversion.** TRM, CGAR and EqR through `adapters/sudoku/` | Converted weights identical to the conversions used for the paper. The PyTorch-versus-JAX check reproduces the recorded one exactly: same puzzles, same per-step flags, zero metric difference |
| **Converted EqR through `scripts/evaluate.py`.** 128 test puzzles at depth 64 | Agrees with the paper's full-test endpoints on 127 of 128 puzzles |
| **ARC runner.** `experiments/arc/run.py` cold start on the first 32 queries (MPS, float32, batch 16) | Every per-step correctness flag and token accuracy matches the saved records; halting scores within 1e-4 |
| **Natural-conflict runner.** `experiments/natural_conflict/run.py`, full run on CPU (JAX 0.10.2, 3.6 minutes on Apple silicon) | All 576 puzzles' displays and all 888 intervened endpoint digits match the saved records; the score and norm audits equal the original values; over 107,892 digit scores the empty-mask pass equals the native update exactly |
| **Seed-1 weights.** The arXiv edition's ancillary export of Attention 192 seed 1 | Its 22 arrays and configuration equal the released `attention_192_seed1.npz` |
| **Figures.** `figures/` for Figures 1 and 6 (Matplotlib 3.11.1) | Renderings pixel-identical to the preprint figures at 150 dpi |
| **MAC counter.** `scripts/count_macs.py` for our six models | Reproduces every per-operation count in `evidence/compute/reference.json`. The SE-RRM half needs SE-RRM's source at its pinned commit and was not rerun here |

**Why 127 of 128.** The paper's full-test runs were sharded on accelerators, so CPU trajectories
need not match step for step.

## Not rerun

These were not rerun for this release; their records are recounted, and their weights or
external model references are supplied:

- the full 422,786-puzzle neural evaluations;
- the training campaigns;
- the full ARC and FPRM inference sets;
- the A.6–A.13 inference experiments other than the natural-conflict test.

Full optimizer histories are not included. A recount verifies the saved observations. It is not
a retraining, a test of checkpoint independence, or a validation of the paper's mechanistic
hypotheses.

**Known numerical sensitivity.** With Attention 128 on CPU, changing the evaluation batch from two
to four moved one puzzle's first correct iteration from five to six. Per-puzzle random draws stay
identical across batch partitions, but recurrent trajectories need not. Bitwise equality is
claimed only for unchanged settings.
