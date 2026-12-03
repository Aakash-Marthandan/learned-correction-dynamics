# Inner-cycle completion probes

These descriptive measurements support Section 3.1 and Appendix A.3.1. They
are separate executions of the selected MLP 192 seed-0 checkpoint (46,000
updates), selected Attention 128 checkpoint (42,000), and ported released EqR.
They do not extend the finding to Attention 192/256 or establish a deduction
algorithm, simultaneous revision, an energy function or mutually supporting
errors inside the representation.

## Recount

```bash
python -m reproduce completion_probes
```

Only NumPy is required. This command independently derives the cohort,
margin, shadow-readout and singles-propagation summaries from the supplied
arrays, checks them against `evidence/completion/summary.json`, and writes
`outputs/completion.json`. No model execution or external data is required.

## Executed protocol

The same 256 difficulty-stratified test puzzles are followed from fixed starts
for 16 noiseless outer iterations: three cycles of six fast updates and one
slow update each. Execution uses float32 CPU arithmetic and batches of 64;
digit-only decoding compares all 81 cells with the reference answer. Margins
were saved as float16 and are promoted to float64 for the descriptive recount.
Puzzle identities, original clues and reference solutions are included.

For each puzzle, kappa is the first exact slow readout among 48. Cohorts require
kappa >= 7 and correctness at readout 48, yielding 134, 122 and 108 puzzles in
MLP/Attention/EqR order. Conclusions condition on these successful trajectories.

For empty cells wrong at all four readouts kappa-4 through kappa-1, compute
the correct digit's score minus the maximum of the eight alternative digit
scores. Let m_j be its median across those cells within a puzzle. Gap closure
is `(m_(kappa-1) - m_(kappa-4)) / -m_(kappa-4)`, summarized by the median across
puzzles with a nonempty cell set and negative initial margin. All cohort
puzzles qualify here. These are raw score margins, not probabilities.

After fast update k, the shadow computes the ordinary slow update on a copy:
`h_shadow = U(h, l_k)`. It is decoded but never fed back into the trajectory.
The sixth shadow equals the actual next slow readout exactly. First exact
shadow update concerns all 81 cells. A correct shadow can subsequently become
incorrect; this statistic is distinct from the stable-cell timing below.
It measures answer availability through the slow-update operation, not a
directly identified semantic content of the fast state.

## Oracle singles comparison

At a given slow readout, retain givens and reference-correct predictions and
erase every incorrect prediction. Repeated parallel rounds then assign all
naked singles (one remaining digit for a cell) and hidden singles (one place
for a digit within a row, column or box). Deduction depth is the assignment
round. Every deduced value is checked against the solution.

The seed lag is kappa minus the first slow readout at which this oracle seed
suffices to solve the puzzle. The order comparison uses the seed at kappa-1
and only cells wrong there. A cell's stable time is the first fast update of
the completing cycle after which every remaining shadow through k=6 is correct
at that cell. Spearman correlations use average ranks for ties, at least five
deducible cells with valid times, and nonconstant ranks. We report the median
of eligible puzzle correlations, not a pooled cell correlation. Most cells
have deduction depth one, limiting ordering variation.

The oracle supplies correctness information unavailable to the network.
Weak association with this particular deduction depth does not exclude
other deductions, different intermediate representations, or computation
within each network application. No mechanism classification is admitted.

## Numerical scope and provenance

The instrumented and reference endpoint totals are 247 versus 241 (MLP),
241 versus 242 (Attention), and 229 versus 225 (EqR). Agreement exceeds
99.98% of empty cells at the first outer iteration and is complete on the
reference-solved puzzles through iteration four; later trajectories can diverge.
These observations do not reproduce the benchmark execution bitwise. The saved
metadata also records exact sixth-shadow score agreement and a zero-distance
replay of the instrumented endpoint. The compact recount independently checks
sixth-shadow decoded equality, not omitted full-state or score tensors.

`export_manifest.json` binds each original research NPZ and every retained or
omitted NPY member. The retained arrays are lossless copies, with no rounding
beyond the original storage. Original inference and analysis source copies in
`evidence/completion/source/` document their executed definitions; their research
entry points require the original archive layout and are not standalone
inference commands. Source-script checkpoint
aliases correspond to the descriptive model names above.

The original experiment also measured state distances and timed interventions.
Those arrays and mechanism labels are not part of these admitted paper results.
In particular, no intact replay under the separate intervention implementation
was saved, so its timing effects are not used as additional causal evidence.
The paper's communication and retained-state claims retain their existing,
separately controlled evidence.
