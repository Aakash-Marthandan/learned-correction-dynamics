# Benchmark-attention diagnostics

This repository contains the completed diagnostics at the same selected EMA weights
as the full-test Attention 128/192/256 benchmark: steps 42,000/40,000/46,000.
These are separate from the earlier 30k recipe ablations and the late MLP study.

## Recount the evidence

```bash
python -m reproduce attention
```

The recount uses NumPy and SciPy, without JAX, network access or external
research files. It writes to `outputs/attention/`, never to the evidence.
It checks all **282,624 decoded predictions in 138 chunks**, reconstructs all
four saved corruption draws, checks paired populations, reruns the conditional
bootstrap intervals, and reproduces the timing,
revision, initialization, preservation, clue-conflict and selection calculations.
Scientific fields must match the original primary, follow-up and v4 records.
Provenance fields distinguish the portable executors from their original sources.

| Assay | Population | Conditions |
|---|---|---|
| Repair | 512 stratified test puzzles; 438 source-error pairs | Fixed start, supplied answer, supplied EqR grid, four count-matched random grids |
| Communication and state | 256 alternating rows of the repair set | Intact, later messages removed, fast reset, slow reset; shared complete first state |
| Initialization | 128 rows of a separate validation pool | Fixed, supplied answer, four independent and four shared Gaussian starts |
| Selection | Same 5,000 test IDs per model, depth 64 | Existing nested 128-start banks under `evidence/selection/` |

The first three assays use float32 CPU execution, batch 128, and 16 outer
iterations. Draw zero is the declared primary repair contrast; the remaining
three draws assess sampling sensitivity. Timing decompositions, clue-conflict
checks and ranking summaries were retrospective analyses. Puzzle intervals
condition on the trained weights and saved draws; they do not measure variation
across training seeds. The attention selection losses are rare, not a large
observed practical bottleneck.

## Files and provenance

`evidence/attention/` includes:

- `inputs/`: exact puzzles, answers, identifiers, strata and supplied grids.
- `attention_*/`: decoded grids, correctness flags, per-carry movements and norms,
  per-chunk metadata and hashes, including the SHA-256 of each chunk's
  full-vocabulary float32 logits. The logits themselves are in the full evidence
  archive. Original validation and embedding-geometry checks are included separately.
- `validation_reference/` and `communication_reference/`: the earlier raw outputs
  against which the original producer checked numerical identity.
- `source_data/` (full archive only): both pinned prepared Sudoku datasets,
  including the diagnostic validation pool. `scripts/prepare_data.py`,
  `make_monitor_set.py` and `make_validation_pool.py` rebuild them from the public data.
- `PROTOCOL.md`, `source_manifest.json`, `output_manifest.json`: unchanged original
  protocol and hashes. Historical paths identify sources, not runtime locations.
- `source_path_map.json`: maps every one of the 48 original dependencies to a
  released file with the same hash. Numerical core files and weights are reused
  from the existing release without modification.
- `original_sources/`: unchanged producer and analysis scripts for provenance.
  Run the adapted code in `experiments/` and `reproduce/`, not these historical scripts.
- `analysis.json`, `followup_analysis.json`, `v4_analysis.json`: unchanged reference
  calculations. The last also includes historical timing and ranking evidence
  elsewhere in the release.

In the full archive the raw output chunks are byte copies, including their
historical source-manifest hash. Here each chunk is re-encoded without its logits,
with every retained array value unchanged (`evidence/provenance/review_export.json`).
To recheck the decoding of the logits, run the full archive's own recount (see
[REPRODUCTION.md](REPRODUCTION.md)). The portable analyzers change filesystem paths and output handling, remove
manuscript-file guards, and add comparisons with the saved scientific results.
They retain the original numerical calculations. `MANIFEST.json` covers both the
original observations and adapted executors. No model weights or original
research files were altered.

## Fresh inference

```bash
python experiments/attention_diagnostics.py smoke --width 128 --unpinned
python experiments/attention_diagnostics.py validate --width 128 --unpinned
python experiments/attention_diagnostics.py run --width 128 --unpinned
```

Repeat `run` for widths 192 and 256. The subcommands do the following:

| Subcommand | What it does |
|---|---|
| `smoke` | Compares one 128-puzzle iteration with the archived predictions and checks the embedding geometry |
| `validate` | Compares the full 16-iteration validation trajectory |
| `run` | Executes every condition and draw for that checkpoint, with resumable, hash-checked outputs |

Outputs go to `outputs/attention_inference/` by default; use `--output DIRECTORY` for another
destination. The archived data stay read-only.

**Strict and unpinned modes.** The runner has two modes:

| Mode | Code it runs | What it checks | Where it works |
|---|---|---|---|
| Strict (default) | The original code | Verifies all 48 original sources by hash; compares archived logits bit for bit | Only in the full archive, which keeps the original layout and the logits (see [REPRODUCTION.md](REPRODUCTION.md)) |
| `--unpinned` | This repository's reorganized code | Compares predictions bit for bit; compares logits wherever the archived logits are present | This repository |

For this release, the unpinned `smoke` and `validate` reproduced the archived Attention 128
predictions bit for bit: all 16 iterations on all 128 validation puzzles, on CPU.

**Requirements and limits.**

- **Cost.** Fresh inference needs the JAX environment and far more computation than recounting.
- **Fixed settings.** The runner keeps the batch size, CPU backend, precision, initialization
  seeds, decoding and branch order.
- **Bitwise differences.** Backend or version changes can produce bitwise differences without
  invalidating the saved-data recount. Do not bypass the checks to claim an exact replay.
- **Other studies.** The 38-checkpoint MLP study's weights are among the additional weights (see
  [MODELS.md](MODELS.md)).
