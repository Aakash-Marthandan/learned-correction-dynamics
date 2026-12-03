# Controls

Three families of controls test the main Sudoku results (Sections 3, 4 and 6; Appendices A.3.1–A.3.3
and A.3.6). Each has an evidence folder, a NumPy-only recount and a statement of scope:

```bash
python -m reproduce extended_controls repair_state_controls structured_replay_controls
python scripts/audit_split_symmetry.py --check   # exact split-equivalence search on your prepared data; slower
```

The recounts write JSON under `outputs/`, check every value against the stored reference, and
need no checkpoint, neural framework, network access or external dataset.

## Extended controls (`evidence/extended_controls/`)

These recount archived observations and add retrospective descriptive measurements. No model was
trained or run for them.

### Supplied grids and ordinary starts

`repair_context.npz` holds the original 512 puzzle IDs with their prepared questions and
solutions. It also holds the saved EqR first-iteration grids with givens restored, and the
ordinary depth-16 endpoint flags and first-update errors for both receivers. The recount uses
the same 438 rows with EqR errors as `interventions/matched_repair.npz`.

- **How receivers start.** The ordinary start uses the receiver's fixed buffers. The supplied
  conditions embed a grid into the slow carry and use the fixed fast buffer.
- **The random grid is reconstructed, not saved.** The original inference did not save it. The
  recount rebuilds it from the documented construction:
  1. `default_rng([20260917, puzzle_id, 77])`;
  2. sample the exact error count from empty cells without replacement;
  3. draw a wrong digit for each selected cell in turn.

  Wrong counts and clues match the archive. The reconstruction does not independently certify
  the original random positions or digits. Its structural statistics stay distinct from the
  saved repair outcomes.
- **Conflicts.** Conflict proportions pool originally empty cells over the 438 grids, counting a
  digit once even when several units expose it. A conflict with a given rejects that digit
  directly. A conflict between predictions does not identify the wrong member: correct cells
  can be involved. These describe decoded grids, not a recovered latent mechanism.

### Released-model comparisons, TRM-cell control and recipes

**Released models.** `comparisons/` holds full-test observations of EqR, CGAR and alphaXiv's
TRM, run through our evaluator, with their saved protocols. The recount joins them to MLP 192
seed 0 by puzzle ID. The port checks in `evidence/port_checks/` apply, and these are not the
original publications' scores. `adapters/sudoku/` regenerates the conversions.

**The TRM-cell control.**

| Property | Value |
|---|---|
| Parameters | 795,909, plus a 32-parameter task table |
| Training budget | 960k updates |
| Selected EMA checkpoint | 660k |
| Depth-16 population | All 422,786 puzzles |
| Depth-64 population | A 100,000-puzzle subset; the MLP records are restricted to the same puzzle IDs |

- **What differs.** The control changes the cell, the state and input representation, and digit
  augmentation together. Inference arithmetic is not matched, and this is one configuration and
  one seed.
- **Training-time estimate.** It uses optimizer-step timestamps from the control and from MLP
  seeds 1 and 2. It excludes warmup, intervals after monitoring or checkpoint boundaries, and
  discontinuous intervals. It approximates training time allocation; it is not a synchronized
  benchmark.

**Recipes.** `recipes/` holds the earlier Attention 256 recipe arms' fixed-start sweeps at depths
16 and 64 on the same 5,000 puzzle IDs. Their depth-64 counts differ slightly from the separate
candidate-bank executions in `selection/`, and each table uses its own execution. Recipe arms
are bundles with one seed and different selected ages. Small differences do not establish zero
effect. Our AdamW optimizer is not identical to the official TRM AdamATan2.

### Split equivalence

The audit reads the training, monitor and test questions from the prepared dataset you build from
the public CSVs ([REPRODUCTION.md](REPRODUCTION.md#data)) and checks each array against the hashes
in `split_manifest.json`; the repository does not redistribute these splits.
`extended_controls/split_symmetry.json` records the result that `--check` compares against.

The audit runs in two stages:

1. An invariant-signature filter selects candidate pairs.
2. Each candidate gets an exact search over 1,296 row and 1,296 column arrangements,
   transposition, and a consistent one-to-one digit map.

It finds zero equivalent pairs. This shows no split puzzle is a relabeled or permuted copy of
another; it does not prove solution uniqueness or erase adaptive use of test results.

`provenance.json` records original paths, hashes and export steps. `published_context.json`
keeps reported comparator values separate from recounted observations.

## Repair and state controls (`evidence/repair_state_controls/`)

Clue-compatible repair and state beyond the readout (Section 4; Appendices A.3.2–A.3.3).
`observations.npz` holds exact saved values:

- **Repair inputs.** The 512 repair inputs, answers, puzzle IDs, difficulty strata and source
  grids; analysis uses the 438 initially incorrect source grids. Four draws per corruption
  family are shared across receivers. Clue-compatible corruptions either sample feasible empty
  cells or keep EqR's wrong-cell locations.
- **Attention predictions.** All 16 decoded predictions for each attention repair condition,
  including the EqR-grid and uniform-corruption references.
- **State interventions.** The 256 inputs and all 16 decoded predictions for five continuations:
  intact, full reset, re-encoded grid, and two readout-preserving continuations. Each model
  starts from the same first state, and the fast state is retained in the added conditions.
- **Ported comparisons.** Per-puzzle early errors and endpoint flags for the ported MLP and EqR
  comparisons.

**Scope.**

- **Intervals.** Legal-grid endpoint intervals resample puzzles within difficulty strata, keeping
  all four draws together. They condition on the trained checkpoint and the saved draws. Clue
  compatibility and location matching do not isolate training familiarity.
- **The state controls.** Both keep the readout-parallel component. One replaces the orthogonal
  component with the initial buffer's. The other draws a fresh direction orthogonal to the
  readout and preserves the component's norm. They are not matched in perturbation size.
  Random replacement keeps fast-state information, scores, norms and the input; it is not
  neutral memory erasure.
- **A bounded precision check.** Readout preservation is algebraic before float32 conversion. A
  separate replay of the first 16 puzzles per model found shifts below 9e-5 and no immediate
  argmax change.

`original_sources/` keeps the exact experiment and precision-check code for reference. It refers
to the research codebase and is not a standalone entry point.

## Structured corruptions and message replay (`evidence/structured_replay_controls/`)

Structured corruptions and message replay (Section 4, Figure 2; Appendices A.3.2–A.3.3).

### Structured corruptions

The 512 diagnostic puzzles, solutions and EqR first grids pair with the repair study; the 438
initially incorrect source grids define the analysis. Each of four structured draws preserves
the puzzle's givens and exact number of wrong cells. Each draw is built as follows:

1. A chain procedure corrupts the solution holders of a chosen wrong digit.
2. Up to 12 sweeps reduce peer duplicates.
3. Eight candidates are generated, and the one with the highest fraction of wrong digits free of
   peer duplicates is kept. Selection uses the grids, never receiver outcomes.

These are answer-informed diagnostic starts, not inference strategies. The construction changes
locations, digits and relationships together; it does not isolate conflict rate as a cause.

**Scope.** "Structured" does not mean fully consistent. MLP and EqR outcomes are saved per-puzzle
summaries. The bootstrap conditions on each checkpoint and the four draws, with 10,000 paired
resamples within difficulty strata. Intervals containing zero do not establish equivalence.

### Message replay

For each of the three attention benchmark models, 256 complete first states continue through
iteration 16. Each puzzle's 42 first-iteration message tensors are replayed at the same network
locations in iterations 2–16, while carries, spatial mixing and the input continue normally.
The population-mean comparison averages each tensor over all 256 puzzles before batching, which
also changes magnitudes and structure.

- **The six Attention 192 discoveries under replay.** Their initial wrong-cell counts are 1, 1,
  1, 3, 4 and 5; three complete at iteration 2 and the rest at 3.
- **Preservation.** Initial correctness is preserved throughout puzzle-specific replay. Repeated
  decoded answers do not certify latent fixed points.

**Implementation checks, run before the replay evidence was admitted.** The saved validation
records cover every complete first carry and prediction-feedback state on all 256 puzzles per
model. Recording without replacement reproduces intact logits bitwise at all 16 iterations on
the first 64 puzzles per model.

`original_sources/` keeps the experiment and validation code for reference. Its historical
category names are decision labels, not claims adopted by the paper.
