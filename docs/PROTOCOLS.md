# Measurement and model protocols

## A step and an answer

Sudoku exactness requires all 81 output cells, including givens, to match the
stored answer. A benchmark outer iteration has H=3 cycles, each containing six
fast updates and one slow update: 21 shared network applications. Each network
has two blocks. Evaluation uses fixed depth, not learned early halting.

The digit field state has nine fields, 81 spatial positions, and a shared width.
Position and cross-field mixers share parameters across digit labels. The exact
equivariance is a construction property; floating-point reduction order can
still perturb a long rollout. The original module name `dec_cell` is retained
for compatibility and does not establish a decimation interpretation.

## Finite trajectories

`trajectory_events` accepts a Boolean array with shape `(steps, cases)`. First
completion is one-based; zero denotes censoring within the recorded horizon.
An any-time loss counts a case with a correct-to-incorrect transition.
A terminal loss counts a case that was correct at least once and is wrong at
the endpoint. Loss followed by recovery contributes only to the former.
All-step retention requires correctness at every observed update. None of
these measurements alone establishes a latent fixed point.

Cell error is measured on initially empty cells, with equal puzzle weighting.
Completion-aligned summaries select a retrospective cohort with first solve
at step 3 or later. They must not be interpreted as an unconditional estimate
over all puzzles or as evidence of no earlier cellwise progress.

## Restarts and selection

Within each scan, candidate prefixes reuse the same ordered draws. Coverage
and selection are evaluated on exactly the same candidates. Selection uses
the minimum recorded residual, with the first stored candidate winning a tie.
Preserve the stored dtype; promoting an already quantized score cannot recover
discarded precision. Separate scans are not guaranteed to have identical
candidate prefixes even when nominal seeds match.

The Sudoku residual is the mean absolute update of both latent components,
averaged over the final three outer iterations. The fixed-buffer rollout is
reported separately from the sampled candidate pool. Sudoku constraints and
givens provide an exact verifier for these uniquely solvable instances, so
candidate coverage is verifier-attainable. The residual comparisons test a
verifier-free return policy.

The older Attention 256 recipe study has a 30,000-update budget and uses its
28,000-update reference checkpoint. It is not the Attention 256 benchmark checkpoint
selected at 46,000 updates from a 50,000-update budget. The TRM recipe study
uses 20,000 puzzles; the attention recipe and extended restart evaluations use
5,000. Full-test benchmark denominators must not be applied to these scans.

## Interventions and repair

- State resets begin before outer iteration two, preserving the shared first
  update. Resetting a carry does not remove computation of that component
  inside subsequent iterations. Report gained and lost successes as well as
  the net accuracy difference.
- Message removal sets the cross-field projection matrices (`fc`) to zero.
  It changes access to other fields' clues and evolving states, and changes
  activations; it does not isolate a particular semantic repair message.
- Answer injection replaces the initial slow state by the answer embedding
  once, with the fast state's fixed buffer. The puzzle remains the conditioning
  input. It measures preservation under that encoding and horizon.
- Matched repair restores givens, matches the number of wrong empty cells,
  re-embeds both grids through the same receiver, and uses the same fast state.
  The included 438-pair comparison uses EqR-derived predictions and matched
  random errors. A count match does not generally imply a latent-distance
  match; the exact canonical-embedding distance statement is representation-specific.

`experiments/trajectory_probes.py` exposes these operations for new measurements. A new
probe on another device or population is not a replacement for an archived
result. Its metadata records its own checkpoint, input, seed, and backend.

## Probabilities

Use the model's trained normalization. The released attention checkpoints use
StableMax. Full-vocabulary and digit-conditional distributions are different
objects. The selected-attention probability files in the separate full archive
contain nine digit logits; the compact files in `evidence/probabilities/` keep
the decoded predictions. The corpus statistics explicitly distinguish
full-vocabulary quantities where available. NLL and Brier scores are averaged over empty cells within a puzzle,
then over puzzles. Confidence ranking is not a calibration measurement.

## Public ARC observation

The released alphaXiv TRM h3l4 model is evaluated on 419 queries from 400
ARC-AGI-1 evaluation tasks, identity augmentation, 16 outer iterations, MPS
float32, with no augmentation vote. The model receives the query input and
its learned task identifier. Evaluation-task demonstrations were included in
the reconstructed training split; they are not passed as demonstrations in
the ordinary query forward call.

The eight-start residual uses the final slow-state update, rather than the
Sudoku final-three-step two-state average. The historical upstream `retain`
mode means demonstration reproduction and carrying the last demonstration's
terminal state into a query; it is not answer-injection retention. The release
names these records `demonstrations_and_transfer.jsonl` to make that distinction
explicit. Small net changes should be reported with their gains and losses.

## Uncertainty and selection

Puzzle-resampled intervals condition on checkpoints; ARC uncertainty should
resample whole tasks. Repeated checkpoints and puzzle observations do not
estimate training-seed variation. Attention 192 and MLP 192 each have three
benchmark training seeds; the matched recurrence comparison uses one seed per
condition. Within-run checkpoints are validation-selected, while the broader
research program was iterative and test-informed. A disjoint dataset split
does not remove program-level adaptive selection.

RG appears only as an appendix reference for a specified state reduction.
The finite reset discrepancies do not establish RG closure or equivalence.
