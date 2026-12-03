# Exploratory potential and update tests

This evidence supports Appendix A.6's exploratory connection to learned relaxation
with memory. Run from the repository root:

```sh
python -m reproduce energy        # or: python reproduce/energy.py --check --output outputs/energy.json
```

The command recomputes the reported point estimates and the included 95% intervals
from compact saved observations. It uses only NumPy and the standard library,
without model execution, fitting or outside data.

## Population and frozen choices

The four width-192, seed-1 factorial checkpoints are `two_state` (44k),
`two_state_dropout` (50k), `one_state` (30k) and `one_state_dropout` (48k), with
dropout respectively 0, 0.2, 0 and 0.2. Their identities match Appendix A.8.
Each follows one fixed-start trajectory for 64 iterations on the same 384 puzzles:
256 from an earlier pool of unsolved puzzles and 128 sampled uniformly. The
discovery/tuning/confirmation split is 192/96/96. Only the 288 discovery and tuning puzzles fit
potential coefficients and update step sizes; the reported confirmation set has
64 earlier failures and 32 uniformly sampled puzzles.

`cohort.npz` retains the 384 public-test IDs, group (0 uniform, 1 earlier failure)
and split (0 discovery, 1 tuning, 2 confirmation). All model arrays follow the
96 confirmation IDs in cohort order. `models_and_methods.json` contains the
frozen nonnegative-mixture coefficients, scales and explicit-update step sizes,
including their original fitting settings. These choices are not refitted by the
recount. `source_provenance.json` binds the omitted original traces, fitting
artifacts, analysis reports, checkpoint identities and independent exporter check
through SHA-256 hashes under neutral labels. The four factorial checkpoints are among the additional
weights (docs/MODELS.md).

## Retained observations

Each model NPZ contains:

- `features` and `offsets`: five float64 component values at iterations 1 through
  the first exact answer, inclusive, or through 64 if never exact. The offsets
  give each puzzle's slice. Postcompletion component values are omitted.
- `endpoints`: the same five components at iteration 64 for every puzzle,
  including those solved earlier.
- `exact_packed`: complete 64-iteration exactness flags, packed along time with
  little-endian bit order. These independently define the retained slice lengths.
- `mse` and `transition_offsets`: per-transition mean-squared next-probability
  error of unchanged probabilities and the explicit update, over the same
  precompletion transitions. The transition entering first completion is included;
  a puzzle exact at iteration 1 contributes no such transition.

The five components use digit-conditional StableMax probabilities, obtained from
the nine digit scores by normalizing `1 + score` for nonnegative scores and
`1 / (1 - score)` otherwise. They are expected same-digit coincidence over the
810 unordered Sudoku peer edges, mean squared unit-digit count imbalance divided
by 8, mean Gini impurity multiplied by 9/8, mean entropy divided by log(9), and
mean mismatch probability at the givens. The other three potentials are the sum
of conflict/Gini/clue terms, that sum plus count imbalance, and the frozen
nonnegative mixture of the five scaled components. No reference-answer measure
is counted among these eight candidate potentials.

The explicit update is `p_new ∝ p * exp(-eta * gradient(E))`, where E is the sum
of the peer-conflict and count-imbalance penalties. Retained MSE observations
compare this prediction and unchanged probabilities with the network's actual
next probabilities. The reader averages transitions within each eligible puzzle
before averaging puzzles; its fractional gain is computed per puzzle before
aggregation.

## What the recount verifies

`reference_results.json` preserves the independently checked source summaries.
The reader rebuilds all eight potentials from the retained components, then
recounts endpoint changes, intervening rises (tolerance 1e-7), precompletion
nonincrease rates and maximum rises. The post hoc completion share is the summed
final-transition change divided by summed first-to-first-exact change, restricted
to puzzles completing after iteration 1; it can exceed one.

Included endpoint-change and fractional-MSE-gain intervals are recomputed using
the original 2,000-draw puzzle bootstrap, seed 2026111307 and recorded offsets.
They condition on the fixed checkpoints and sampled populations, not independent
training runs. All point estimates and included intervals are checked against
their archived values.

The full logits, postcompletion component traces, fitting score tensors and the
four additional checkpoint files are not bundled. Consequently this is a
statistical recount from derived observations: it reconstructs potential sums
and their summaries, but does not reconstruct the five components or explicit
update predictions from raw scores, or refit their coefficients. During export,
those observations were recomputed from the original score arrays using an
independent NumPy implementation and checked against the source reports. The
stored hashes identify the omitted inputs. Net potential decrease and prediction
of the learned update remain separate tests, as in A.6.
