# Prediction, cooperation, communication and delay

This compact saved-record package supports Sections 4–4.1 and Appendices A.9–A.10 (Tables 24–26 and the adjacent prose). It includes observations and grouping identifiers, not only final summaries. Puzzle IDs are indices in the experiment's public puzzle pool; they preserve pairing and bootstrap clusters. Run the recount from the repository root:

```sh
python -m reproduce messages_and_cooperation
python reproduce/messages_and_cooperation.py --check      # original study only
python reproduce/cooperation_followup.py --check          # width-128 follow-up only
```

Only NumPy and the Python standard library are needed. The original study’s reader compares 649 archived quantities against independently recomputed results, including the published bootstrap endpoints, at absolute tolerance `1e-10`. `reference_results.json` contains the archived comparison values; it is not used to calculate the results. `source_hashes.json` identifies the original saved records by neutral labels and SHA256 hashes. Package-level hashes verify the distributed files.

The follow-up reader reports each horizon twice: with all observations pooled, and with each puzzle weighted equally. With equal weights the four-iteration contrast stays positive, and the one-iteration interval includes zero (Appendix A.9).

## What is included

| Files | Observation unit and retained information | Recount |
|---|---|---|
| `prediction_{128,192,256}.npz`, `frozen_prediction.json` | State, dose/set and four reserved wrong cells; source-precision present-state features, realized edit counts, displayed and solution digits, sampled IDs, frozen predictor/baseline coefficients and normalization | Prospective log-loss gain and interval, calibration at all five doses, eligible puzzles/states |
| `cooperation_*.npz` | State, fraction/pair and four reserved cells; no-edit, A, B, joint and additive displayed digits; solutions, states, puzzle IDs, sampled cohorts | First-iteration levels, joint-minus-additive contrast and interval; equal-puzzle sensitivity; includes the second width-192 training run |
| `cooperation_128_followup.npz`, `cooperation_128_followup.protocol.json` | The registered width-128 follow-up on a fresh cohort of 1,024 puzzles: the same five displayed digits at each of one to four iterations after the edit, with the state arrays | Joint-minus-additive contrast, levels and equal-puzzle sensitivity at k = 1 to 4; k = 4 was the registered primary horizon (`reproduce/cooperation_followup.py`) |
| `substitution_192.npz` | Correction-pair metadata, reserved-cell solutions and displayed digits for the natural, replay, additive and matched-control arms | Levels, excess over additive score prediction, paired reductions and intervals; random, other-pair and evaluation-cell-only controls |
| `early_delay_{128,192}.npz` | All 32 complete-grid correctness flags for every puzzle in all six arms | Discovery, preservation, retained answers and pulse-recovery contrasts/intervals |
| `late_delay_192.npz` | Cohort labels, 16-iteration prefix correctness, 32 subsequent correctness flags and relative state distances | Settled-cohort eligibility, retained answers, first loss and lag/replay distances |
| `replay_{128,192,256}.npz` | Intact and later-replay complete-grid correctness flags, through iteration 16 | Initial correct answers preserved, and later intact discoveries recovered, for replay commencing at iterations 4, 6 or 8 |
| `conflicts_{128,192,256}.npz` | All target classes, state/puzzle identifiers, original grids, target/control metadata, finite masks and displayed digits for intact/conflict/control arms | Table 26 class counts, arm levels and intervals, paired control-minus-conflict contrast and interval |
| `messages_{128,192,256}.npz` | Corruption metadata and original float32 nine-score vectors at the selected conflicting peer, other peer and supplied-error cell | Response insertion/removal coefficients and intervals; immediate repair and margin effects under all four remote-replay controls |

## Definitions and weighting

**Prospective prediction.** The present-state logistic predictor uses corrected fraction and its square, score gap, invisible-state commitment, visible conflicts, wrong-peer count, wrong-cell count and iteration. The comparison predictor uses only the last two features. Features are standardized with the frozen training means and standard deviations; the exported coefficients produce all probabilities afresh. Each dose has three correction sets. The file stores features once per state/cell and edit information once per set, then expands the original observation order during recount. Calibration compares mean prediction with mean observed correctness within each dose. The earlier fitting dataset and optimization are not repeated here: this package verifies frozen-model prospective evaluation, not model fitting.

**Cooperation and substitution.** Each state–pair–evaluation-cell observation has equal weight. The additive displayed digit is `argmax(score_A + score_B - score_noedit)`, after conversion of the archived float32 scores to float64; ties select the lowest digit. Exported decoded digits are sufficient to independently recount correctness and the registered contrasts. These compact records omit the full neural score tensors and message tensors. The additive digit is therefore an exported observation, rather than recalculated from full logits by this script. The export was checked against the saved full-score records. An additional equal-puzzle cooperation summary is included as a weighting check. The second width-192 cooperation run uses the same frozen reader and bootstrap seed as the first width-192 run.

**Replay and delay.** Boolean flags were obtained by comparing every cell in a saved predicted grid with its solution; they are whole-puzzle correctness, not average cell accuracy. Early arms share their first two iterations. The late settled cohort is defined using both the cohort label and correctness throughout prefix iterations 9–16; the label alone is insufficient. Late distances retain their original float32 values. The compact paper's intact, lag-1, lag-2 and replay arms are retained; auxiliary noise/probe arms are outside this package's scope.

**Conflict paths.** Targets include all recorded classes (0: wrong with a same-digit peer; 1: wrong without one; 2: correct control; 3: correct with a same-digit peer). The published contrasts concern classes 0 and 3. Finite masks determine arm-specific and paired eligibility; in particular, the width-192 wrong-target paired denominator differs from its total target count. The bootstrap population contains all target puzzles, even where a particular class contributes zero observations. The class-3 correctness contrast equals the negative of the archived changed-digit contrast. State grids, target positions, peer counts, clue counts and matching-fallback flags are retained for checking class and control eligibility.

**Remote responses.** Score differences are formed in float32 before conversion to float64, matching the frozen reader. An insertion coefficient is the sum of inserted-response/full-response inner products divided by the sum of full-response squared norms. Removal reports one minus the corresponding coefficient. The target-cell margin is the true-digit score minus the supplied wrong-digit score; `phi` measures the share of the intact margin gain removed by replay. These are ratios of pooled sums, not means of per-state ratios. The partner, matched other-peer, matched non-peer and all-other-cell controls are all retained.

## Bootstrap conventions and scope

All intervals are percentile 95% whole-puzzle bootstrap intervals. Prediction uses 2,000 draws with seed `[20261011,25,width,1]`; cooperation uses 10,000 with `[20261109,3,width]`; substitution uses 10,000 with `[20261114,3,condition]` or `[20261114,4,contrast]`; early delay uses 10,000 with `[20261110,width,contrast]`. Natural conflict paths use 5,000 multinomial puzzle reweightings with `[20261116,13,width]`, shared across all statistics. Remote-message ratios use 5,000 index resamples with seed `20261117`. The script preserves archive order where the original paired reader samples by position. No bootstrap interval is copied into the calculation or adjusted to match a reported endpoint.

The records permit independent analysis of the reported saved outcomes and controls without downloading model checkpoints. They do not rerun neural interventions, regenerate latent states, or refit predictors. Later cooperation horizons, conditional predictors and exploratory attention maps are omitted because they are outside the compact A.9–A.10 claims supported here.
