# Models and weights

Names identify trained weights and how they were evaluated. Different names are not interchangeable instances of one architecture.

## Weight format

Every released file is an array-only `.npz` in the format `recursive-reasoning-weights-v1`. It holds the arrays `a0000, a0001, ...` and a
JSON `metadata` entry with the configuration, the selected step, the weight kind and the SHA-256 of the training checkpoint it was
exported from. Use `recursive_reasoning.checkpoints.load_weights` to read a file, and `save_weights` to write one; loading never
executes pickle data. The files hold the selected parameter averages (EMA), exported bit for bit. Optimizer states are not
included. The ConceptARC models kept no average, so they are exported as trained (`raw`).

## Benchmark models (in `checkpoints/`)

| File | Model | Parameters | Training seed | Selected update | SHA-256 |
|---|---|---:|---:|---:|---|
| `attention_128.npz` | Attention 128 | 623,365 | 0 | 42,000 | `80f5c885bce8cea3…` |
| `attention_192.npz` | Attention 192 | 1,057,925 | 0 | 40,000 | `e4a25230dde3179e…` |
| `attention_256.npz` | Attention 256 | 1,967,621 | 0 | 46,000 | `f1d75cb7b8d99866…` |
| `mlp_192_seed0.npz` | MLP 192 | 789,125 | 0 | 46,000 | `dacefe1790b3fc77…` |
| `mlp_192_seed1.npz` | MLP 192 | 789,125 | 1 | 46,000 | `1fb326b03bb4ca03…` |
| `mlp_192_seed2.npz` | MLP 192 | 789,125 | 2 | 46,000 | `51cce562f9b39f98…` |

Recipes are in `configs/`. Parameter counts exclude an unused 32-entry task table.

## Additional weights (release assets)

Fetch them with `python scripts/download_artifacts.py weights`; they land in `checkpoints/<group>/`. Each row records the SHA-256 of
the file and of the training checkpoint it was exported from. The full hashes are in `checkpoints/catalog.json`.

### `seed_runs_and_factorial` (5 files, 21 MB)

| File | Model | Update | Weights | Paper | SHA-256 |
|---|---|---:|---|---|---|
| `attention_192_seed1.npz` | Attention 192, training seed 1 (two states, no dropout; also the factorial two-state cell) | 44,000 | ema | Table 1; Section 4.2, A.7.1, Table 21; A.8, Tables 22-23, Figure 6; A.9 second width-192 run; A.12, Table 28 | `e7cdd035349128a3…` |
| `attention_192_seed2.npz` | Attention 192, training seed 2 (two states, no dropout) | 48,000 | ema | Table 1; A.8, Table 22B; A.12, Table 28 | `aa8fcf0b7c1f6950…` |
| `attention_192_one_state_seed1.npz` | Width-192 factorial: one state, no dropout, seed 1 | 30,000 | ema | A.6; A.8, Tables 22A-23, Figure 6 | `1466bbcb3ad04943…` |
| `attention_192_dropout_seed1.npz` | Width-192 factorial: two states, dropout 0.2, seed 1 | 50,000 | ema | A.6; A.8, Tables 22A-23, Figure 6 | `b29332bde9e7c664…` |
| `attention_192_one_state_dropout_seed1.npz` | Width-192 factorial: one state, dropout 0.2, seed 1 | 48,000 | ema | A.6; A.8, Tables 22A-23, Figure 6 | `39c81e89a8437765…` |

### `trm` (4 files, 81 MB)

| File | Model | Update | Weights | Paper | SHA-256 |
|---|---|---:|---|---|---|
| `trm_baseline_seed0.npz` | Our TRM, baseline recipe, seed 0 | 50,000 | ema | Section 6, Tables 13-15 | `79bc5c1e7f20ece8…` |
| `trm_baseline_seed1.npz` | Our TRM, baseline recipe, seed 1 | 40,000 | ema | Section 6, Tables 14-15 | `d22354a6ba54e1c3…` |
| `trm_anchors.npz` | Our TRM, answer anchors only | 42,000 | ema | Section 6, Tables 14-15 | `423a889029d6ab77…` |
| `trm_random_starts.npz` | Our TRM, randomized starts only | 48,000 | ema | Section 6, Tables 14-15 | `50b408193834f725…` |

### `attention_256_recipes` (4 files, 32 MB)

| File | Model | Update | Weights | Paper | SHA-256 |
|---|---|---:|---|---|---|
| `attention_256_30k_reference.npz` | Earlier Attention 256 recipe study (30k budget): reference | 28,000 | ema | A.3.5-A.3.6, Tables 6, 14, 17 | `71dfd7d22d52f78a…` |
| `attention_256_30k_no_random_starts_or_anchors.npz` | Earlier Attention 256 recipe study: no randomized starts or answer anchors | 30,000 | ema | A.3.5-A.3.6, Tables 14, 17 | `05118e5e920d44b3…` |
| `attention_256_30k_no_damping_or_noise.npz` | Earlier Attention 256 recipe study: no damping or update noise | 20,000 | ema | A.3.6, Tables 14, 17 | `bfd2676681eaf160…` |
| `attention_256_30k_changed_batch_and_rate.npz` | Earlier Attention 256 recipe study: batch 272 and learning rate 5e-4 | 22,000 | ema | A.3.6, Tables 14, 17 | `575d88534837126b…` |

### `controls_and_conceptarc` (4 files, 21 MB)

| File | Model | Update | Weights | Paper | SHA-256 |
|---|---|---:|---|---|---|
| `trm_cell_control.npz` | TRM-cell control matched to MLP 192 parameter count | 660,000 | ema | Section 3; A.3.6 | `4152f2282573cdde…` |
| `mlp_384.npz` | MLP 384, selected at 16k of a 30k budget | 16,000 | ema | A.3.3, Table 9; A.3.1 | `fab60449a234dd4b…` |
| `conceptarc_model_a.npz` | ConceptARC answer-canvas model A | 53,333 | raw | A.4.3, Table 18 | `f9b2be57961bbbd8…` |
| `conceptarc_model_b.npz` | ConceptARC answer-canvas model B | 53,333 | raw | A.4.3, Table 18 | `9515d61909990136…` |

### `mlp_192_seed0_series` (38 files, 120 MB)

The seed-0 MLP 192 training run at every 4,000 updates from 2k to 150k: the 38 checkpoints of the initialization
series (Section 5, Figure 3, Table 11; Appendix A.11, Table 27). Training continued past the 50k benchmark budget; step 46k is
the released `mlp_192_seed0.npz`. File names give the step, for example `mlp_192_seed0_step_094000.npz`.

## Identities

| Paper label | Identity and role | Records |
|---|---|---|
| Attention 128 / 192 / 256 | Our digit-field, attention-based benchmark solvers. EMA weights at 42k / 40k / 46k updates. The paper's headline, 99.59%, is the mean of Attention 192's three training runs (seeds 0–2). | `configs/`, `checkpoints/`, `evidence/models.json`, `evidence/training_runs/` |
| Two-state / one-state × dropout (width 192) | Attention 192 seed 1 trained four ways: two states or one state, with or without training-only attention dropout 0.2. Parameter count and network applications per iteration are matched. | `configs/attention_192_*_seed1.json`, `evidence/training_runs/` |
| Earlier Attention 256 | A separate recipe study on a 30k budget; its reference was selected at 28k. | `evidence/extended_controls/recipes/`, `evidence/selection/attention_256_30k_*` |
| MLP 192 | The digit-field model with MLP mixers. Three benchmark seeds at 46k. The seed-0 run continued to 150k for the initialization series. | `evidence/models.json`, `evidence/initialization/` |
| MLP 384 | An earlier MLP digit-field model with mean coupling across fields, selected at 16k of a 30k budget. | `evidence/interventions/`, `evidence/state_reset/` |
| Our TRM | Separately trained cell-token TRM: MLP mixing, hidden dimension 512, two shared blocks, 81 cell tokens plus 16 learned prefix positions. Four recipes share a 50k budget, batch 768 and learning rate 1e-4: baseline seed 0 (selected at 50k), baseline seed 1 (40k), answer anchors only (42k), randomized starts only (48k). | `evidence/model_identity/trm_*.json`, `evidence/selection/` |
| TRM-cell control | A smaller cell-token control (795,909 parameters), matched to MLP 192's parameter count. Selected at 660k of a 960k budget. | `evidence/extended_controls/comparisons/x5_*` |
| Released Sudoku TRM / CGAR / EqR | The public weights, converted into our evaluator, with documented deviations from native execution. | `evidence/extended_controls/comparisons/`, `evidence/port_checks/`, `adapters/sudoku/` |
| Released ARC TRM | alphaXiv's h3l4 ARC-AGI-1 checkpoint, step 259,320. Its training saw the evaluation tasks' demonstrations; query outputs were withheld. | `evidence/arc/`, [ARC.md](ARC.md) |
| FPRM | The released ARC EMA weights, step 518,071. An exploratory 40-query assay whose historical task-ID correspondence is unverified. | `evidence/arc/followups/`, [ARC.md](ARC.md) |
| ConceptARC A / B | Our earlier time-conditioned answer-canvas models, each at 53,333 steps and trained depth six, with support-only fitting of a 32-dimensional task vector. | `evidence/arc/supporting/` |

**How our TRM is built.** It uses the three-cycle, six-fast / one-slow recurrence: 21 applications
of the two-block stack per outer iteration, damping 0.05 and training update noise 0.01. It uses
digit-specific token embeddings rather than digit fields, and it is neither the released Sudoku
TRM nor the TRM-cell control.

**How the ConceptARC models differ.** They use the earlier native cell, not the Sudoku digit-field
architecture. Both recipes use answer-derived starts; B also uses random full-colour canvas
starts with probability 0.15. They are distinct training conditions, not replications of one
isolated ingredient.

## Aliases in the records

Historical run names remain in some records so that joins stay valid:

| Alias | Model |
|---|---|
| C5, C7, C8 | MLP 192 seeds 0, 1, 2 |
| C0 | MLP 384 |
| X0 | Our TRM baseline, seed 0 |
| A0 / A1 / A2 | Our TRM baseline seed 1 / answer anchors only / randomized starts only |
| X5 | TRM-cell control |
| SA128 / SA192 / SA256 | The attention benchmark models |
| SA256, SA256S, SA256L, SA256O | The earlier Attention 256 recipe arms: reference, no starts or anchors, no damping or noise, batch 272 with learning rate 5e-4 |
| S1, S2, U1, D1, UD1 | Attention 192 seed 1, seed 2; one state; dropout; one state with dropout (all seed 1) |
| C53, Dri | ConceptARC models A, B |
| EQR, CGAR, TRMPUB | The released Sudoku models |

**A naming error in two file names.** In `evidence/selection/`, `attention_256_30k_batch_lr.*`
holds SA256L (no damping or noise, 20k), and `attention_256_30k_optimizer.*` holds SA256O
(batch 272 with learning rate 5e-4, 22k). The protocol inside each file names its checkpoint, and
the paper's tables use the correct labels.
