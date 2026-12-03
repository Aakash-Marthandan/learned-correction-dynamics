# Retained context and response transfer

This directory supports Section 4.2, Appendix A.7 (Tables 19–20) and
Appendix A.13 (Table 30). It contains compact observations from the saved inference runs, all
conditions used by those tables, frozen Sudoku bases, and a standalone statistical
reader. No new model run is needed to reproduce these reported estimates.

From the repository root:

```sh
python -m reproduce response_transfer
```

Only NumPy and the Python standard library are needed. The full check recomputes
point estimates and the original-seed confidence intervals; to omit the bootstrap, run
`python reproduce/response_transfer.py --check --quick`. The recounted values are written to
`outputs/response_transfer.json`. Reference values are comparison targets only;
none enters the estimation or bootstrap.

The same family also runs `reproduce/transfer_sensitivity.py`, the two exploratory
checks of Appendix A.7: it refits the Sudoku full-minus-random contrast with separate
recipient slopes, then restricts the original fit to identical digit swaps, resampling
whole puzzles 10,000 times (seed 20261203). Its reference values are in
`sensitivity_reference.json`. The full-transfer contrast in Table 19 is `S`
in `reference_results.json`. To save the standalone transfer reader's results, add
`--output PATH` to its command; relative paths use the repository root.

## Scope and provenance

`source_hashes.json` records SHA-256 hashes of the full source archives, their
receipts, source reports, checkpoint files and frozen-basis files under neutral
identifiers. These full archives are larger than the compact exports included
here. `protocol.json` identifies the checkpoints and retains the numerical
intervention checks recorded during model execution. Its `null` minimum-gap
entries denote shards with no eligible observation, whose original minimum was
positive infinity. They do not denote failed checks.

During export, the archive hashes were checked against the saved receipts.
Every exported Sudoku evaluation digit was checked against the corresponding
nine-way score argmax. Every disruption flag was recomputed from the saved
81-cell predictions and solutions. ARC target logits and strongest alternative
logits were extracted from the saved twelve-way logits; correctness was computed
from the saved decoded tokens. The standalone reader then reconstructs the
table statistics from these compact observations, independently of the source
analysis code.

The check reruns statistical analysis, mask/pair consistency, and frozen-basis
geometry. The intervention-validity measurements in `protocol.json` are archived
execution checks, not new inference checks. Recreating the original model
trajectories and random controls requires model weights, input data, initial
histories and the inference implementation. The benchmark Sudoku weights are in
`checkpoints/`. The third-party ARC checkpoint is
identified by its hash; this directory does not redistribute it. Full state
tensors, later horizons, discovery-basis fitting inputs, and experiments not
reported in these current tables are outside this compact export.

## Table 19: Sudoku response transfer

`sudoku_192.npz` and `sudoku_256.npz` retain 192 and 155 eligible puzzles,
respectively, from fresh pools of 384 puzzles per width. Each puzzle has two
rows: direction 0 uses the fixed history as recipient and the Gaussian history
as donor; direction 1 reverses the roles. Histories are taken after iteration 1.
At least twelve wrong cells are shared. Four are reserved for evaluation. The
remaining shared errors supply four correction masks at each of three doses
(25%, 50%, 75%). Masks are shared across histories and conditions. A correction
swaps displayed and solution digit vectors in both states at the selected cells.

Array schema (S = twice the number of eligible puzzles):

| Array | Shape / contents |
|---|---|
| `condition` | Eight named conditions in the stored outcome order |
| `puzzle`, `direction` | S puzzle identifiers and paired directions |
| `initial_grid`, `solution` | S × 81 integer digit grids |
| `evaluation_cells`, `target_digits` | S × 4 reserved cell indices and labels |
| `evaluation_digits` | S × 8 × 3 × 4 × 4: state, condition, dose, mask, evaluation cell |
| `correction_masks` | S × 3 × 4 × 11 packed bytes; 81 little-endian cell bits |
| `frozen_basis`, `readout` | Float64 compact basis and readout vector |
| `discovery_puzzles` | Puzzle identifiers used to fit the basis, disjoint from evaluation |

Digit outcomes retain their original integer precision. The supplied basis has
24 columns at width 192 and 32 at width 256. It was frozen on separate discovery
puzzles by selecting the half of pair-directions with the strongest donor
alignment under full transfer beyond its control, followed by leading singular
directions of the invisible-state differences and orthonormalization against the
readout. The reader verifies orthonormality, readout invisibility and separation
of discovery/evaluation identifiers; it does not refit the basis.

The eight conditions are intact, full transplant, full-vector control, compact
transplant (`lead`), compact control, remainder transplant (`rem`), remainder
control, and combined component control (`comb_ctrl`). For invisible difference
Delta, the compact component is Q Q^T Delta; the remainder is Delta minus that
component. Component controls match each component's magnitude and inner product
with the recipient within its subspace. The combined control sums those draws.
The full-vector control matches the donor invisible vector's norm and angle to
the recipient. Controls are drawn once per cell/digit vector and direction and
held fixed over correction masks. Fast state, input and immediate digit scores
are retained by the transplant. The archived execution gates include score and
display preservation, subspace geometry, norm/angle matching and state restoration.

The outcome is mean correctness over the four untouched cells after one further
iteration. Center the four mask outcomes within each history, condition and
dose. Regress a centered condition contrast on centered intact donor response,
centered intact recipient response and an intercept. The donor coefficient is
the first fitted coefficient. Centering cancels each condition's uncorrected
continuation, so that continuation need not be stored for this statistic.

Table 19 reports full minus full-vector control, compact minus compact control,
full minus combined control, compact effect minus half the total effect, and
full minus compact. The half-strength contrast uses a joint bootstrap, not a
difference of separately computed interval endpoints. Each of 2,000 draws
resamples whole puzzles, preserving both directions and all masks/doses. Seeds
are `[20261013, 27, width, j]` with j = 1, 3, 5, 6 and 8 in table order. Intervals
are the 2.5th and 97.5th percentiles. The reader also recomputes all seven
non-intact coefficients against intact, including the main-text coefficient pair.

The width-256 compact lower bound is near zero and can change sign under other
bootstrap seeds; these are the registered interval draws used by the table.

## Table 20: one-time state disruption

`disruption_128.npz`, `disruption_192.npz`, and `disruption_256.npz` preserve all
four paired arms on the same 256 puzzles: intact, repeated readout-invisible
replacement, one replacement before iteration 2, and one before iteration 4.
Replacement retains digit scores, fast state and input. `puzzle` lists identifiers;
`condition` fixes arm order. `exact_bits` has shape 4 × 256 × 2 bytes, storing
sixteen exact-grid correctness flags with little-endian bit order. The first bit
is iteration 1. `iterations` is 16.

The reader counts every endpoint, verifies the shared first-iteration status,
and checks that both one-time arms preserve all initially correct answers at the
endpoint. For width 192, it also verifies the three temporary losses after
replacement before iteration 2 and their recovery from iteration 3. No interval
is reported for these counts. The flag export is sufficient to recount the
table and these trajectory statements; individual grid predictions are omitted.

## Table 30: ARC response transfer

`arc.npz` contains the registered repetition on the released ARC TRM checkpoint:
123 eligible queries from 122 tasks, represented by 246 recipient/donor directions.
The screened confirmation pool has 370 queries from 352 tasks. Forty-eight
separate pilot tasks fixed the measurement. The repetition uses fresh Gaussian
histories, correction masks and controls on the same checkpoint and confirmation
task pool. It is not a test on a new task pool.

`query`, `task` and `direction` retain pairing and task membership. Directions use
the same fixed/Gaussian recipient convention as Sudoku. `screen_query`,
`screen_task`, `screen_solved` and `screen_shared_errors` preserve the eligibility
screen: neither history solved and at least twelve shared color-to-color errors
inside the target grid. The reader checks the selected query set against that
screen. This screen is a saved observation, not a new model evaluation.

`evaluation_tokens`, `target_tokens` and `initial_evaluation_tokens` have shape
246 × 4. `correction_masks` has shape 246 × 3 × 4 × 113 packed bytes, encoding
900 little-endian token bits. Masks are shared across both directions and all
conditions, and avoid the four evaluation sites. Six conditions comprise intact,
full transplant and four independently drawn norm/angle-matched controls.
Full transfer copies invisible slow features at 900 answer positions and all
sixteen prefix vectors while retaining fast state, input and task embedding.
At the prefix the control operates in the full space. Minimum-norm pseudoinverse
edits exchange displayed/target color logits without changing immediate shape.

`target_alternative_logits` has shape 246 × 6 × 3 × 4 × 4 × 2: direction,
condition, dose, mask, evaluation token, and (target, strongest alternative).
The two logits preserve the original float32 values. Cast to float64 before
subtracting and averaging over evaluation tokens. `evaluation_correct` stores
the corresponding decoded-token correctness flags. Keeping separate control
outcomes is essential: the four controls are averaged after computing each
outcome, not by averaging logits before computing it.

The primary outcome is standardized margin. For each query, compute the RMS
of the centered intact margins over both directions, all three doses and four
masks at the first horizon. This one scale is shared by every condition. Queries
with scale below 0.01 would be excluded; none is. Token correctness and raw margin
are also recounted. Center masks and fit the same donor/recipient regression as
above, using full-minus-intact and average-control-minus-intact outcomes.

The bootstrap resamples 122 whole tasks, retaining all queries, directions,
doses, masks and controls within each task. For metric index m (standardized
margin = 0, correctness = 1, raw margin = 2), the 20,000-draw seeds are
`[20261016, 31, m, 1, j]`: j = 1 for full, 2 for the jointly bootstrapped
full-minus-average-control difference, and 3 for average control. A draw is
unidentified when residual donor information after projecting out recipient and
intercept is at most 1e-9 of total donor information. Such draws count outside
both interval ends rather than being discarded; none occurs in these rows.

The reader also repeats the prespecified influence check: leave out each task,
select the task with the largest squared deviation of the omitted-task contrast
from their mean, and bootstrap the remaining tasks. Omission seeds are
`[20261016, 31, 0, 50, 17]` for full and the same list with a final `1` for its
contrast. The selected task, variance share, complete leave-one-task-out ranges
and omission intervals are checked against the saved record.

All regressions use float64. The portable bootstrap forms per-cluster OLS
sufficient statistics, preserves the original pseudorandom draw order, and
solves the resulting three-column systems in batches. This is algebraically
equivalent to resampling all rows; differences from the original numerical
summation order are checked within 1e-9. The original-seed intervals, rather than
fresh arbitrary-seed estimates, are the default verification target.
