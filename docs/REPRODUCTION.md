# Reproduction

There are three levels of reproduction, in increasing cost:

1. **Recount saved observations.** `python -m reproduce` recomputes the mapped estimates from the
   per-puzzle records in `evidence/` and checks them against stored reference values. It is
   deterministic and portable, and needs only NumPy and SciPy. No model runs.
2. **Run released weights.** The evaluator and the diagnostic runners load the checkpoints in
   `checkpoints/` (and the additional weights) and repeat the inference. Full-test inference
   costs far more than recounting, and fresh trajectories can differ with backend, precision
   and batch size (see *Numerical conventions*).
3. **Retrain.** `scripts/train.py` trains any recipe in `configs/`. A new training run is a
   replication of the recipe, not a bitwise reconstruction of the original accelerator runs and
   their interruption schedules.

## Environments

| Purpose | Install | Python |
|---|---|---|
| Recounts | `pip install -r requirements-recount.txt` (NumPy 2.5.1, SciPy 1.18.0) | ≥ 3.12 |
| Models: training, evaluation, diagnostics, tests | `pip install -r requirements.txt` (adds JAX 0.10.2, Optax, Matplotlib, pytest) | ≥ 3.12 |
| Released ARC and Sudoku models, MAC counting | additionally `pip install -r requirements-arc.txt` (PyTorch 2.14.0 and the upstream models' dependencies) | ≥ 3.12 |

The pinned JAX installation runs on CPU. Install the JAX build for your accelerator
separately if you need one. `pip install -e .` installs `recursive_reasoning` as a package. The
scripts also work from the repository root without installing.

## Data

Download `train.csv` and `test.csv` from
[sapientinc/sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme) into `data/`
(git-ignored), then build the fixed splits:

```bash
python scripts/prepare_data.py --train data/train.csv --test data/test.csv --seed 0 --k 1000 --n-val 64 \
  --out data/sudoku_extreme_seed0.npz
python scripts/make_monitor_set.py --npz data/sudoku_extreme_seed0.npz --train-csv data/train.csv \
  --out data/sudoku_extreme_seed0_mon512.npz
python scripts/make_validation_pool.py --npz data/sudoku_extreme_seed0_mon512.npz \
  --train-csv data/train.csv --out data/sudoku_extreme_seed0_val10k.npz
python scripts/check_data.py data/sudoku_extreme_seed0_mon512.npz
```

**The splits.**

- The first 1,000 sorted selected rows are the training sample; the original 64 validation rows
  follow.
- The monitor set adds 448 disjoint training-file rows (seed 20260908), making the 512-puzzle
  validation monitor used for checkpoint selection.
- The validation pool draws 10,000 further training-file rows (seed 20260914) outside the
  training and monitor rows. The initialization studies use its first 128 rows.

**Checking the data.** Training seeds vary initialization and augmentation, but the benchmark
split stays at dataset seed zero. `check_data.py` compares the arrays with the hashes in
`evidence/split_manifest.json`. `scripts/audit_split_symmetry.py` repeats the exact search for
puzzles related across splits by digit relabeling, row/column permutations or transposition. It
finds none, and it takes longer than the recounts. It reads `data/sudoku_extreme_seed0_mon512.npz`
built above and checks its question arrays against the manifest. Neither this repository nor the
full archive redistributes the prepared datasets: build them here from the public CSVs.

`evidence/smoke_inputs.npz` holds the selected training and validation examples and the first
eight test puzzles, for small demonstrations. Its eight-puzzle test portion is never the
benchmark.

## Training

```bash
python scripts/train.py --recipe configs/attention_128.json \
  --data data/sudoku_extreme_seed0_mon512.npz --out outputs/attention_128
python scripts/select_checkpoint.py outputs/attention_128 --key val_t16_ema --second-key val_t16 --tie earliest
```

**What a recipe contains.** `configs/` has one recipe per released model:

- the six benchmark models;
- Attention 192 seeds 1 and 2;
- the three other arms of the width-192 two-state / one-state × dropout comparison.

Each recipe fixes the architecture, batch, augmentation, learning-rate schedule, supervision,
answer anchors, randomized starts and EMA. It also records the selection rule, the selected step
and the run's resume history. `--smoke` runs three tiny CPU updates as a check, not a benchmark.
`--single-device` changes the device arrangement, not the cost.

**Budgets and resumes.**

- The attention benchmark runs first had a 30,000-update budget, later extended to 50,000.
  Resuming restores parameters, optimizer, EMA and random-generator state; the persistent
  example carries reset, as they did originally.
- To stop without changing the schedule, use `--stop-after`. To extend a 30k schedule, restart in
  the same output directory with `--steps 50000`.
- An uninterrupted 50k run is not bit-identical to the original runs.

The selected attention steps are 42k, 40k and 46k; the MLP benchmark uses 46k for each seed.

## Evaluation

```bash
python scripts/evaluate.py --ckpt checkpoints/attention_128.npz --ema \
  --npz data/sudoku_extreme_seed0_mon512.npz --split test \
  --t-total 64 --record-by-step --batch 128 --out outputs/attention_128_d64
python scripts/evaluate.py --ckpt checkpoints/attention_128.npz --ema \
  --npz data/sudoku_extreme_seed0_mon512.npz --split test \
  --subsample 5000 --t-total 64 --k-init 128 --batch 128 --out outputs/attention_128_k128
```

- The first command is the full-test benchmark, which takes hours on a CPU. Add `--subsample N`
  for a quick check.
- The second runs a 128-start restart bank with residual and verifier selection.
- Use `--help` for sharding and merging.
- Raw counts, arrays and the configuration are saved next to each summary.
- The evaluator reads the release's array-only `.npz` weights and never unpickles third-party
  files.

**Reading a restart bank.** Section 6 pools only Gaussian-start endpoints. For a pool of size
`k`, coverage is `mi_exact_k[:, :k].any(axis=1).mean()` over the saved arrays (for the paper's
runs, `evidence/selection/<run>.npz`), and residual-selected accuracy is `t1r_at_k[str(k)]` in
the summary (`evidence/selection/<run>.protocol.json`). The verifier summaries
`exact_acc_vote` and `vote_at_k` also include the fixed start.

## Numerical conventions

Record the backend, dtype and batch size with every result. Candidate random draws are tied to
puzzle IDs and draws, but floating-point recurrent trajectories can change with batch-dependent
kernels. With Attention 128 on CPU, changing the batch from two to four moved one puzzle's first
correct iteration from five to six. Bitwise equality is claimed only for an interrupted and
resumed evaluation with unchanged settings.

The paper's full-test records come from accelerator runs. For converted EqR, a CPU spot check
agreed on depth-64 correctness for 127 of 128 puzzles.

## Probes and diagnostics

**Trajectory probes.** `experiments/trajectory_probes.py` records trajectories and explicit state
interventions on a released solver. It supports:

- fixed and Gaussian starts;
- answer injection;
- fast and slow carry resets;
- message removal after a shared first update.

Its matched-repair mode creates a new declared random-corruption experiment. The archived
438-pair observations remain in `evidence/interventions/`.

**Final-attention diagnostics.** `experiments/attention_diagnostics.py` reruns the attention
diagnostics on the three benchmark attention models: repair, communication, resets,
initialization, timing and ranking. Its strict validation stops on any bitwise difference from
the archived outputs. See [ATTENTION_DIAGNOSTICS.md](ATTENTION_DIAGNOSTICS.md).

**Natural conflicts.** `experiments/natural_conflict/run.py` repeats the experiment of
Section 4.2 and Appendix A.7.1 from the released Attention 192 seed-1 weights (fetch them with
`python scripts/download_artifacts.py weights-seed-runs-and-factorial.zip`). It runs the
ordinary fixed and Gaussian histories through two updates on all 64 pilot and 512 confirmation
puzzles and checks every display against the saved records. For the 37 selected puzzles it then builds the full and
matched-random slow-state transplants in both directions, applies the three edge conditions, and
checks all 888 intervened endpoint digits. It also compares the empty-mask forward pass with the
native update on all 148 edited inputs, and finishes with the saved-observation recount.
`--quick` stops after the pilot and the first 64 confirmation puzzles.

```bash
python experiments/natural_conflict/run.py
```

The original ran on CPU with JAX 0.10.2. The runner stops at the first difference, so a
different backend or version that changes a marginal digit decision is reported, not hidden.

## Figures

`figures/` redraws the architecture schematic (Figure 1) and the depth comparison from saved observations
(Figure 6). See [figures/README.md](../figures/README.md).

## Released comparison models

- **Sudoku (TRM, CGAR, EqR).** `adapters/sudoku/` downloads the public weights at pinned
  revisions, converts them into our evaluator and checks each conversion against the model's own
  PyTorch code. See [adapters/sudoku/README.md](../adapters/sudoku/README.md).
- **ARC-AGI (released TRM, FPRM).** `experiments/arc/` runs the paper's ARC experiments through the
  shared adapter in `adapters/arc/`. See [ARC.md](ARC.md).

## Arithmetic cost

`scripts/count_macs.py` computes dense inference MACs from the released weight shapes and from
SE-RRM's pinned official implementation. See [COMPUTE.md](COMPUTE.md).

## Downloads and the full archive

`python scripts/download_artifacts.py --list` lists the release assets. Every asset and every
extracted file is checked against its recorded SHA-256.

- `python scripts/download_artifacts.py weights` fetches the additional weights into
  `checkpoints/<group>/`.
- `python scripts/download_artifacts.py full-archive` fetches the full archive into
  `full_archive/`.
- `python scripts/restore_withheld.py --train-csv data/train.csv --test-csv data/test.csv`
  rebuilds the archive's three withheld data files byte for byte from the public CSVs and
  restores them, after which the archive's own tools run unchanged.

**What the full archive is.** It is the complete evidence package archived on 25 September 2026,
from which the initial observations in `evidence/` were exported; later additions are
documented in [PROVENANCE.md](PROVENANCE.md). The compact evidence keeps every recount's
inputs, with array values unchanged, but omits the raw attention logits and some unused arrays.
The release withholds the archive's three files that hold the full Sudoku-Extreme test split (two
prepared datasets and a copy of the split questions); `full_archive/WITHHELD.json` lists them, and
`scripts/restore_withheld.py` rebuilds them byte for byte. The commands under [Data](#data)
rebuild the same arrays; only the input paths recorded in each file's `meta` differ.
`evidence/provenance/review_export.json` records each omission and re-encoding. The full archive
keeps its original code layout and tools.

**Rechecking logit decoding and replaying the diagnostics.**

```bash
cd full_archive
python tools/verify_release.py                   # its own 871-file manifest
python tools/reproduce_attention.py              # full-logit analyzers: decode every saved logit
python tools/run_attention_diagnostics.py verify # strict pins for bitwise replay (see ATTENTION_DIAGNOSTICS.md)
```

**Verified for this release.** All three commands pass on the extracted asset. The full-logit
recount decodes all 282,624 saved outputs from their logits and matches every original finding.

## What is recount-only

Some inference code belongs to the research codebase and is not packaged here as a portable
runner:

- the experiments added in Appendices A.6–A.13, except the natural-conflict experiment
  (A.7.1), which runs from `experiments/natural_conflict/run.py`;
- the original MLP-era interventions;
- fresh ConceptARC task-vector fitting.

For each of these:

- Its observations are included, and its recount recomputes the mapped estimates.
- Its evidence folder identifies the exact producing scripts by SHA-256.
- The weights it ran on are released.
