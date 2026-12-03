# Initialization, state swaps, stopping and return accounting

Run from the repository root:

```bash
python -m reproduce initialization_and_stopping
```

This checks saved observations against independent reference summaries and writes
`outputs/initialization_and_stopping.json`. It requires NumPy and the Python
standard library. No model is run.

## Paper coverage

- Section 5 and Appendix A.11 (Table 27): the original MLP initialization series,
  new Gaussian starts and score-preserving slow-state swaps.
- Section 6.2 and Appendix A.12 (Table 29): full-test first-valid stopping for the
  original attention checkpoints and separately measured latency.
- Appendix A.12 (Table 28): extending first-valid stopping from 16 to 64 iterations
  for the three Attention 192 training runs (`first_valid_caps.npz`).
- Section 6's failure accounting: answers never reached, reached but unavailable,
  or available but not selected.

The original observations are reused from `evidence/initialization/`,
`evidence/benchmark/`, `evidence/selection/` and `evidence/arc/`; the original
files are unchanged. The additional files in this directory contain observations,
not just summary counts.

The family runs three readers:

| Reader | Covers | Reference |
|---|---|---|
| `reproduce/initialization_and_stopping.py` | Everything listed above except Table 28 | `reference_results.json` |
| `reproduce/initialization_series.py` | The MLP series by checkpoint and start, the outcomes and fresh draws at 94,000 updates, and the swap counts with sham and stable controls, read directly from `evidence/initialization/` and the files here | `series_reference.json` |
| `reproduce/first_valid_caps.py` | Table 28: puzzles unfinished at 16, solved at 17–64, recovery, and mean iterations at each cap for seeds 0, 1 and 2 | `first_valid_caps_reference.json` |

`first_valid_caps.npz` stores, for training seeds 0, 1 and 2 (rows) and the 422,786
test puzzles in ascending ID order, the first iteration whose grid passes the validity
check (1 to 64), or zero if none does. The seed-0 row equals the zero-based indices in
`first_valid_192.npz` plus one, converting the missing value −1 to 0.
`python -m reproduce training_runs` checks every row against the endpoint flags at both
caps. The arrays were exported from the first-valid fields of the full-test records of
each run (seed 0: SHA-256 `5b949fb8d75ed42d6ea62cc2e526561949094fa2ae5d6340ef5a1fb319005dea`;
seed 1: `51cf9139ca63acd8e96400d61f9c8cd91e200cf9ab3cdd6947b946b0523885da`; seed 2:
`a413f2e27bbeef0e17b70d0f88db3fe7f72020939418d976c901ed74b0ec1e4b`).

## Initialization and swaps

The original MLP run uses 128 validation puzzles and 16 outer iterations. Saved
observations at 38 checkpoints are in `evidence/initialization/`. The recount
selects the 25 checkpoints after 50,000 optimizer updates, then computes endpoint and ever-correct summaries
for fixed, independent Gaussian and shared Gaussian starts. It also checks the
within-budget 22k example and the transient shared-start loss at 90k.

`starts_STEP.npz` stores the original baseline flags and new draw flags with
shape (16 iterations, 128 puzzles), plus their puzzle indices. At 94k there are
eight independent and eight shared new starts; 46k, 90k and 98k each have two of
each. Each draw is evaluated separately, without selecting the best draw.
Metadata records the saved random seeds and draw names. Only Boolean correctness
and integer indices are exported; the values are unchanged.

`swaps_STEP.npz` stores both intact trajectories and both directions of slow,
readout-invisible slow, fast and joint-state replacements, plus sham reassembly.
For each puzzle, the recount selects the earliest zero-based index t in 1..15
where both trajectories are correct at t-1 and the fixed trajectory alone loses
correctness at t. This is the next-iteration event used in Table 27. Stable
controls use the earliest index at which both stay correct, excluding every
puzzle selected for imminent loss. The script recomputes case counts, rescue,
reverse-transfer, endpoint and control counts. `reproduce/initialization_series.py` also
counts the iteration at which each imminent loss occurs (Section 5.1). At 94,000 updates the
60 losses fall at iterations 2 to 16, 20 of them at iteration 3
(`loss_iterations_reference.json`).

The exported numerical gates record the original maximum digit-score changes
(below 9.1e-7). These gates are archived diagnostics, not freshly reconstructed
from latent states in this package. The evidence omits full latent trajectories; the 38 sets
of weights are catalogued separately in [docs/MODELS.md](../../docs/MODELS.md).

## Stopping

For each submitted attention width, `first_valid_WIDTH.npz` retains the original
zero-based first-valid index as a signed byte (-1 means never valid). Its row order
is exactly that of the corresponding original
`evidence/benchmark/attention_WIDTH_d64.npz`. Export checks verify the IDs and
packed exact-correctness arrays against the source. Signed-byte storage is
lossless because the values range from -1 to 63.

The recount unpacks all 64 correctness flags, verifies equality of first-valid
and first-exact indices, and recomputes first-valid return, endpoint correctness,
temporary losses and mean charged iterations. A never-valid puzzle is charged
all 64 iterations. The validity indices were computed from decoded grids in the
original evaluation; this recount checks the saved indices rather than decoding
unbundled full-test grids again.

## Timing

`timing_128.csv` and `timing_192.csv` preserve all 128 per-puzzle timing rows
and their original decimal precision. The recount checks fixed/stopped
correctness and validity-index agreement, then computes both mean latencies,
their ratio and mean iterations. Ratios are ratios of sample means, not means
of per-puzzle ratios.

The measurements use batch one, float32 JAX 0.10.2 on an Apple M5 Pro, with
synchronization after each iteration and both paths running the same update and
validity check. Compilation, first calls and warm-up are excluded. These
measurements concern these stopping implementations; Table 1's
cross-model comparison counts arithmetic. The timing cohort and full-test
trajectory cohort are separate and can have different trajectories.

## Accounting and checks

For full trajectories, U is ever-correct, C is the available endpoint, and A is
the answer returned. For endpoint-only candidate banks, U is unmeasured; C is
coverage and A follows minimum stored residual with earliest-index ties.
The recount preserves saved score precision and computes all included prefix
curves. It also recounts the released ARC fixed trajectory and endpoint bank
separately, including their union.

`reference_results.json` holds the independently saved analysis values used for
verification. `source_hashes.json` identifies the original source bytes under
neutral study names; it contains no private paths. This family introduces no
confidence-interval estimate, refitting or new random inference.

