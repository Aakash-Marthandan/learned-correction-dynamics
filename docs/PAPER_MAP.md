# Paper map

Where each result of *Learned Correction Dynamics in Recursive Reasoning Models* lives in this
repository. Section, table and figure numbers follow the arXiv edition; a concordance with the
conference revision is at the end. For each result the map gives four things:

- **Evidence:** the folder under `evidence/` that holds the saved observations.
- **Recount:** the `python -m reproduce <family>` that recomputes the reported values from those
  observations and checks them against stored reference values.
- **Fresh run:** the closest available runner or plotting script. For inference limits, see
  [REPRODUCTION.md](REPRODUCTION.md).
- **Weights:** the models involved, either in `checkpoints/` or among the additional weights
  described in [MODELS.md](MODELS.md).

`python -m reproduce --list` prints the families. Every recount needs only NumPy and SciPy.

## Main text

| Paper | Result | Evidence | Recount | Fresh run | Weights |
|---|---|---|---|---|---|
| §1 | The MLP example: one shared Gaussian start raises a checkpoint from 31 to 125 solves | `initialization/` | `initialization_and_stopping` | `experiments/trajectory_probes.py` | MLP 192 seed-0 series |
| §2, Figure 1 | Models: the digit-field cell, one outer iteration, parameter counts | `models.json`, `model_identity/` | `main_results`; `tests/test_parameter_groups.py` | `figures/architecture.py`; `src/recursive_reasoning/` | six benchmark |
| §3, Table 1A | Full-test accuracy at 16 and 64 iterations; dense MACs | `benchmark/`, `compute/`, `training_runs/` (three runs) | `main_results`, `training_runs` | `scripts/evaluate.py`, `scripts/count_macs.py`, `scripts/train.py` | six benchmark; Attention 192 seeds 1–2 |
| §3, Table 1B | Published results under other protocols (EBR, CRAM, The Lagrangian Brain and others) | — | — (cited, not recomputed) | — | — |
| §3 | Common-evaluator gaps at depth 64: MLP 192 seed 0 against the released EqR, CGAR and TRM | `extended_controls/comparisons/` | `extended_controls` (`common_evaluator_d64`) | `scripts/evaluate.py`; `adapters/sudoku/` | MLP 192 seed 0; released Sudoku models (downloaded) |
| §3 | What the two-state design contributes: the matched factorial | `training_runs/` | `training_runs` | `scripts/train.py` with the factorial recipes; `scripts/evaluate.py` | factorial arms |
| §3.1–3.2 | Correction before exact completion; answer preservation | `trajectories/`, `completion/`, `probabilities/`, `attention/` | `main_results`, `completion_probes`, `attention` | `experiments/trajectory_probes.py`, `experiments/attention_diagnostics.py` | MLP 192 seed 0, attention ×3, released Sudoku models |
| §4, Figure 2 | Matched-error repair; constraint structure; structured corruptions; message replay and its paired outcomes | `attention/`, `interventions/matched_repair.npz`, `extended_controls/`, `repair_state_controls/`, `structured_replay_controls/` | `attention`, `main_results`, `extended_controls`, `repair_state_controls`, `structured_replay_controls` | `experiments/attention_diagnostics.py`; `adapters/sudoku/` for EqR grids | attention ×3, MLP 192, EqR |
| §4 | Can two corrections help each other? Joint versus additive corrections | `messages_and_cooperation/` | `messages_and_cooperation` | see *Generators* | attention ×3, Attention 192 seed 1 |
| §4.1 | Continued communication: message removal and replay, conflict paths, substitution, delay | `attention/`, `structured_replay_controls/`, `interventions/`, `messages_and_cooperation/` | `attention`, `structured_replay_controls`, `main_results`, `messages_and_cooperation` | `experiments/attention_diagnostics.py`; see *Generators* | attention ×3, MLP 192 / 384 |
| §4.2 | Carry resets; readout-invisible replacement; response transfer at fixed scores | `attention/`, `state_reset/`, `repair_state_controls/`, `response_transfer/` | `attention`, `main_results`, `repair_state_controls`, `response_transfer` | `experiments/attention_diagnostics.py`; see *Generators* | attention ×3; our TRM; EqR |
| §4.2 | Which cell changes without a supplied correction? (natural conflicts) | `natural_conflict/` | `natural_conflict` | `experiments/natural_conflict/run.py` | Attention 192 seed 1 |
| §5, Figure 3 | Initialization exposes solving capability | `initialization/`, `attention/`, `initialization_and_stopping/` | `main_results`, `attention`, `initialization_and_stopping` | `experiments/trajectory_probes.py`; see *Generators* | MLP 192 seed-0 series |
| §5.1 | What happens after a solution is reached: retention; the 60 losses after a shared correct grid and the iterations at which they occur; slow-state swaps | `initialization/`, `initialization_and_stopping/` | `initialization_and_stopping` | see *Generators* | MLP 192 seed-0 series |
| §6, Figure 4 | Coverage versus selection in nested restart pools | `selection/`, `extended_controls/recipes/` | `main_results`, `restart_selection`, `extended_controls` | `scripts/evaluate.py --k-init` | our TRM ×4; earlier Attention 256 ×4; attention ×3 |
| §6.1 | How training changes which candidate wins | `selection/`, `attention/` | `main_results`, `attention`, `extended_controls` | `scripts/evaluate.py --k-init` | as above |
| §6.2 | When the answer can be checked: first-valid stopping and timing | `initialization_and_stopping/` | `initialization_and_stopping` | see *Generators* | attention ×3; Attention 192 seeds 1–2 |
| §7, Figure 5 | Released ARC TRM: demonstration fit, query coverage, discovery over time, candidate pool | `arc/` | `main_results`, `arc_boundary`, `arc_followups` | `experiments/arc/run.py`, `experiments/arc/depth_extension.py` | released ARC TRM (downloaded) |
| §7 | Response transfer in the released ARC TRM | `response_transfer/arc.npz` | `response_transfer` | see *Generators* | released ARC TRM |

## Appendices

| Paper | Contents | Evidence | Recount |
|---|---|---|---|
| A.1 | Reading guide and notation | — | — |
| A.2, Tables 2–4 | Architecture, digit symmetry, training states and optimization, data splits and diagnostic populations | `models.json`, `split_manifest.json`, `extended_controls/split_symmetry.json`, `port_checks/` | `main_results`; `scripts/audit_split_symmetry.py` (on your prepared data); `tests/test_parameter_groups.py` |
| A.3.1, Tables 5–6 | Depth sweeps, released-model comparisons, decoded progress, completion-conditioned timing, inner-cycle probes | `benchmark/`, `depth/`, `extended_controls/comparisons/`, `trajectories/`, `completion/` | `main_results`, `extended_controls`, `completion_probes` |
| A.3.2, Tables 7–8 | Matched-error repair; clue-compatible and structured corruption controls | `attention/`, `interventions/`, `extended_controls/`, `repair_state_controls/`, `structured_replay_controls/` | `attention`, `main_results`, `extended_controls`, `repair_state_controls`, `structured_replay_controls` |
| A.3.3, Tables 9–10 | Communication and carry interventions; message replay; slow state beyond its readout | `attention/`, `state_reset/`, `interventions/`, `structured_replay_controls/`, `repair_state_controls/` | `attention`, `main_results`, `structured_replay_controls`, `repair_state_controls` |
| A.3.4, Tables 11–12 | The 38-checkpoint MLP series; attention initialization | `initialization/`, `attention/` | `main_results`, `attention`, `initialization_and_stopping` |
| A.3.5, Tables 13–16 | Candidate generation, ranking and nested pools; tie bounds, the exact subset expectation and the plurality bound | `selection/`, `attention/` | `main_results`, `attention`, `restart_selection` |
| A.3.6, Table 17 | Recipe sensitivity; TRM-cell control | `extended_controls/recipes/`, `extended_controls/comparisons/` | `extended_controls` |
| A.4.1–A.4.2 | Released ARC TRM conditioning, trajectories and pools; FPRM diagnostics, including task-ID reassignment | `arc/`, `arc/followups/` | `arc_boundary`, `arc_followups` |
| A.4.3, Table 18 | Supplied-answer retention and discovery (ConceptARC A/B) | `arc/supporting/` | `arc_boundary` |
| A.5 | Relation to prior work | `extended_controls/published_context.json` | — |
| A.6 | Reduced dynamics and candidate energies; exploratory potentials and the update test | `energy/` | `energy` |
| A.7, Tables 19–20 | Retained context and response transfer; the two sensitivity checks; recovery after one disruption | `response_transfer/` | `response_transfer` |
| A.7.1, Table 21 | Which cell changes in a natural conflict | `natural_conflict/` | `natural_conflict` |
| A.8, Tables 22–23, Figure 6 | Matched two-state recurrence; three training runs; the depth comparison; common-grid continuation | `training_runs/` | `training_runs` (Figure 6: `figures/depth.py`) |
| A.9, Tables 24–25 | Predicting repair; cooperative corrections; the width-128 follow-up at one to four iterations, pooled and with equal puzzle weights | `messages_and_cooperation/` | `messages_and_cooperation` |
| A.10, Table 26 | Conflict paths, remote responses, message substitution, replay and delay | `messages_and_cooperation/` | `messages_and_cooperation` |
| A.11, Table 27 | Initialization robustness; slow-state swaps at identical answers | `initialization_and_stopping/` | `initialization_and_stopping` |
| A.12, Tables 28–29 | Stopping, return rules and error accounting; extending first-valid stopping across three runs | `initialization_and_stopping/` | `initialization_and_stopping`, `training_runs` |
| A.13, Table 30 | Response transfer in the released ARC TRM: the prespecified repeat (the first test is described from its records and is not recounted here) | `response_transfer/` | `response_transfer` |

Where an evidence folder has a `README.md`, it gives the methods, populations, precision and
scope. Shared conventions are in [PROTOCOLS.md](PROTOCOLS.md). The control families are described in
[CONTROLS.md](CONTROLS.md), the final-attention diagnostics in
[ATTENTION_DIAGNOSTICS.md](ATTENTION_DIAGNOSTICS.md), and ARC in [ARC.md](ARC.md).

## Figures

| Figure | Script or data | Recount of the plotted values |
|---|---|---|
| 1 | `figures/architecture.py` (schematic) | — |
| 2 | `attention/`, `structured_replay_controls/`, `repair_state_controls/` | `attention`, `structured_replay_controls`, `repair_state_controls` |
| 3 | `initialization/`, `attention/` | `main_results`, `attention`, `initialization_and_stopping` |
| 4 | `selection/` | `main_results`, `restart_selection` |
| 5 | `arc/` | `arc_boundary`, `main_results` |
| 6 | `figures/depth.py` | `training_runs` |

`python figures/<name>.py outputs/figures/<name>.pdf` redraws Figures 1 and 6; see
[figures/README.md](../figures/README.md).

## Generators for Appendices A.6–A.13

These observations come from inference runs on the released weights and on the additional
weights. The recount for each family checks the corresponding estimates from the saved
observations.

- **Runnable here:** the natural-conflict experiment (A.7.1), from the released seed-1 weights,
  with every display and intervened digit checked against the saved records
  (`experiments/natural_conflict/run.py`). Its operations module also implements the
  readout-orthogonal transplant and its matched random control used by the A.7 transfer
  experiments.
- **Recount-only:** the other A.6–A.13 experiments. Their inference code belongs to the research
  codebase. Each evidence folder's `source_hashes.json`, `source_provenance.json` or protocol
  file identifies the exact scripts, inputs and outputs by SHA-256; see
  [REPRODUCTION.md](REPRODUCTION.md#what-is-recount-only).

## Concordance with the conference revision

The preprint adds §6.2 and A.7.1. Figures and tables moved:

| Conference revision | arXiv edition |
|---|---|
| Figure 1 | Figure 2 |
| Figure 2 | Figure 3 |
| Figure 3 | Figure 4 |
| Figure 4 | Figure 5 |
| — | Figures 1 and 6 (new) |
| Tables 1–20 | Tables 1–20 |
| — | Table 21 (new: natural conflicts) |
| Tables 21–26 | Tables 22–27 |
| — | Table 28 (new: first-valid stopping across three runs) |
| Table 27 | Table 29 |
| Table 28 | Table 30 |

Records inside `evidence/` that were archived for the conference revision keep their original
labels where those labels are data (for example, field names and original source files).

## Two record-naming notes

- In `evidence/selection/`, the files named `attention_256_30k_batch_lr.*` hold the arm with no
  damping or update noise, selected at 20k. The files named `attention_256_30k_optimizer.*` hold
  the batch-272, learning-rate 5e-4 arm, selected at 22k. The protocol inside each file names its
  checkpoint. `evidence/extended_controls/recipes/` and the paper's Tables 14 and 17 use the
  correct labels.
- Historical run aliases remain in some records to preserve joins:

| Alias | Model |
|---|---|
| C5, C7, C8 | MLP 192 seeds 0, 1, 2 |
| C0 | MLP 384 |
| X0 | Our TRM baseline (A0 is its seed 1; A1 is answer anchors only; A2 is randomized starts only) |
| X5 | TRM-cell control |
| SA128, SA192, SA256 | The attention models |
| C53, Dri | ConceptARC models A, B |
| S1, S2, U1, D1, UD1 | Attention 192 seed 1, seed 2, and the three other factorial arms |

  [MODELS.md](MODELS.md) lists them all.
