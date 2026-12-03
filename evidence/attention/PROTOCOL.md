# Final attention checkpoint transfer study

Declared 23 September 2026, before new inference. The author requested closing
the mechanistic coverage gaps in the exact models behind the paper's benchmark.
This study adds observations; it does not modify the frozen account, manuscript,
public release, original weights, or historical experiments.

## Questions and scope

Test configuration-dependent repair, dependence on continued communication and
retained state, and initialization-dependent discovery/preservation in selected
Attention 128/192/256 EMA checkpoints at updates 42k/40k/46k. These are the
released benchmark weights, one training seed per width. Inference interventions
do not identify training ingredient effects, message semantics, latent fixed
points, or the cause of the benchmark advantage. The MLP 94k initialization
collapse is not a required or predicted outcome of these selected models.

All fresh rollouts execute 16 complete outer iterations, without noise, early
halting, clue clamping, or weight updates. CPU JAX float32, batch 128, full
11-token vocabulary, existing released evaluation step and its arithmetic order.
Record every prediction and original float32 logit, both carry residuals and
their norms. Fixed initialization uses the evaluator's first-update path.
Explicit supplied starts use its continuation path. These routes are separately
identified and checked; results are not substituted for accelerator benchmarks.

## Populations and conditions

1. **Repair:** all 512 historical difficulty-stratified repair IDs, with primary
   analysis on the 438 EqR grids containing at least one wrong empty cell.
   Run ordinary fixed start, correct-answer embedding, saved EqR first-grid
   embedding with clues restored, and four exactly error-count-matched random
   grids. The fast state is fixed for every supplied-grid condition; the
   original clues remain input. Random draw 0 reproduces the documented
   NumPy RNG `[20260917, puzzle_id, 77]`, including sequential wrong-digit draws.
   Draws 1–3 use `[20260923, puzzle_id, 77, draw]` with the identical construction.
   All four grids are saved before inference and shared across receivers.
   The 74 zero-error rows are preservation controls, excluded from repair rates.
   Correct-answer controls also cover the entire 512-puzzle population.
2. **Communication and memory:** the same 256 historical communication IDs,
   exactly every second row of the sorted repair population. Compute a first
   state once per batch and branch it into intact continuation, fast reset,
   slow reset, and messages removed after iteration 1. Each reset restores
   that component to its fixed buffer before iterations 2–16 while preserving
   all inner computation. Message removal zeros only the two `fc` value
   projections, retaining queries/keys and residual/normalization operations.
   Every branch uses the identical complete first carry and first logits.
   This is a new reset population, shared with communication, not the older
   disjoint 256-puzzle reset population. No cross-population baseline is reused.
3. **Initialization:** the same first 128 rows of the separate validation pool
   used in the MLP initialization study. Run fixed start, injected correct
   answer, four independent full Gaussian draws per puzzle, and four shared
   full Gaussian draws reused across all puzzles. Use standard deviation 1,
   float32 NumPy draws `[4242, local_id, draw, 7]`; shared draws set local_id=0.
   Shared draw j equals independent draw j for local row 0, so the two families
   are not independent replications. Report every draw, not a best draw chosen
   with answers. No claim about norm-controlled or broadcast-only changes.

## Existing evidence to recount, without more neural execution

Recount cellwise progress before completion from saved final-checkpoint
128-puzzle, D16 stratified trajectories. Report each checkpoint's own cohort
with first success at iterations 3–16, earlier reduction, remaining error,
improved/tied/worsened counts, early completions and censored cases.
Also recount the three final D64/k128 banks on their common 5,000 test IDs:
coverage, residual selection, paired gains/losses, strict displacement of old
correct selections, stored float16 precision and earliest-index ties. These
populations are distinct from fresh diagnostics and remain labeled separately.

## Outcomes and analysis

Primary repair contrast: paired random-minus-EqR endpoint exactness for draw 0;
draws 1–3 test corruption-draw sensitivity. Also report the per-puzzle average
over all four draws against EqR, error at updates 1/2/4/8/16, first success,
any/terminal correctness losses, and supplied-versus-ordinary paired outcomes.
Matching wrong count also matches distance and norm in each receiver's shared
role embedding; numerically verify the algebra using the actual weights.
This does not isolate clue conflict or another error property as a cause.

For memory, report endpoints, paired losses/gains and the full correctness
trajectory for each reset against its own intact run. For communication,
separate discovery among initially incorrect rows from losses among initially
correct rows, and check empty-cell versus all-cell exactness. Interpret lesions
as functional dependencies, with activation/clue-access confounds retained.

For starts, report endpoint, ever-correct, any loss, terminal loss and all-step
injected-answer retention. Compare each Gaussian draw against fixed; summarize
variation across draws without calling it training-seed uncertainty. Finite
sample ceiling effects and null/reversed effects are results, not run failures.

Paired 95% percentile puzzle-bootstrap intervals use 10,000 draws, seed 20260923.
Repair resampling preserves the original eight equal-sized rating strata;
after eligibility filtering, resample within each stratum. Resampling the
average over four corruptions clusters all draws of a puzzle together. These
are descriptive pointwise intervals conditional on checkpoints and saved draws,
not confirmatory significance tests or universal model-class estimates.

## Execution gates and preservation

Before admitting fresh results, reproduce all three archived D16/128/batch128
fixed-start traces: verify checkpoint/configuration identities and compare
every decoded prediction and original digit logit, not just aggregate accuracy.
If exact reproduction fails, stop and diagnose before continuing the queue.
Also compare the Attention 128 shared-first-state intact/message-off run with
its original 256-puzzle records. New carry resets must share their first
state/readout bit-for-bit. Check all outputs for finite values; check corruption
counts, givens, sample IDs, embedding geometry and changed parameter leaves.

The author additionally requested full use of local CPU and memory where that
improves throughput. The machine reports 18 physical/logical CPU cores (6
performance and 12 efficiency) and 48 GiB RAM. Independent model workers may
run concurrently after a timing check, retaining batch 128 and identical
within-model operations. Concurrency is an execution choice, not a new
experimental arm. Avoid swapping or reducing numerical precision for speed.

Runs are resumable at saved batch/condition boundaries. Every
chunk carries protocol/source/input/checkpoint identity; incompatible files
must fail rather than be overwritten. Pin sources and prepared inputs before
inference, and verify them again at completion. Independently rescore saved
predictions, cross-check argmax against original logits and reconstruct random
draws. Keep a progress record, log, timing and output manifest. Automatic
analysis reports incomplete status until all expected outputs pass checks.
Any numerical failure or protocol change is recorded explicitly before retry.

No additional training, cloud allocation, clue-legal corruption experiment,
latent-state semantic edit or manuscript amendment is authorized by this
protocol. Such follow-ups are separate scientific questions, not necessary
conditions for reporting the present results.
