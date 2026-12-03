# Which endpoint of a natural Sudoku conflict changes next?

This folder supports Section 4.2 ("Which cell changes without a supplied correction?"),
Appendix A.7.1 and Table 21. It holds the untreated displays for every screened puzzle, the two
endpoint digits after every intervention, the two protocols written before their outcomes, and
the original analysis outputs.

```sh
python -m reproduce natural_conflict            # recount from the saved observations (NumPy only)
python experiments/natural_conflict/run.py      # fresh CPU inference from the released seed-1 weights
```

The recount reconstructs both cohorts, the eligible conflicts, the selected conflict in each
puzzle, the prespecified contrasts with their puzzle-bootstrap intervals, and the descriptive
accounting of which cell changed. The fresh run needs the additional weights
(`python scripts/download_artifacts.py weights`); see
[experiments/natural_conflict/run.py](../../experiments/natural_conflict/run.py).

## Model

Attention 192, training seed 1, the validation-selected EMA weights after 44,000 updates
(`checkpoints/seed_runs_and_factorial/attention_192_seed1.npz`; source checkpoint SHA-256
`45267905f1bd8ae246de403f3434c4408607a9fa09b4f03172a2e4cd8c63612f`). The original analysis
ran on CPU with NumPy 2.5.1 and JAX 0.10.2.

## Population and comparison

At the first iteration of fixed-start and Gaussian-start trajectories, two non-given peer cells
had to display the same duplicated digit in both histories, with one of them correct. Each
endpoint also needed a matched alternative: a non-given peer with the same row, column and box
relation, displaying a different digit in both histories. In the untouched next update, the two
histories had to abandon opposite single endpoints. Reference answers only identified eligible
pairs and labeled the endpoints. The network received the puzzle and its own state, never a
supplied correction.

The independently drawn pilot found opposite choices on 8 of 64 puzzles, meeting the decision
rule written before those trajectories were run. On the disjoint 512-puzzle draw, 247 puzzles
had shared conflicts, 237 had a geometry-matched alternative, and 37 had histories that
abandoned opposite single endpoints. The 37 puzzles contributed 64 eligible conflicts; one was
selected per puzzle with the recorded random stream, and each was tested in both transplant
directions. Selecting on opposed untreated choices makes this an estimate for that population.
The example in Section 4.2 is puzzle 85586, the first selected puzzle in screening order.

A **full transplant** copies the donor's readout-orthogonal slow features while preserving the
recipient's current digit scores and fast state. Its **random control** uses features in the same
readout-orthogonal space, matching the donor's norm and its angle with the recipient's original
vector for each field and cell. One control draw serves all three edge conditions. The **edge
intervention** removes the two directed attention edges between the conflicting cells in the
duplicated digit's field, at every spatial mixing stage of the one update. Its control removes
two geometry-matched alternative edges from the same endpoints. On 14 of the 37 puzzles the two
alternative edges share a key; they remain two distinct directed edges.

For each history, *y* is the indicator that the wrong endpoint abandons the duplicated digit
minus the same indicator for the right endpoint. Each full-minus-random difference is signed
toward the untreated donor's choice and averaged across both directions within a puzzle.
Intervals are 95% percentiles of 10,000 puzzle-level bootstrap draws.

| Condition | Aligned full-minus-random difference | 95% interval |
|---|---:|---:|
| Intact | 0.378 | [0.149, 0.608] |
| Conflicting peers blocked | 0.149 | [0.014, 0.297] |
| Matched other peers blocked | 0.284 | [0.068, 0.514] |
| Matched other block minus conflict block | 0.135 | [-0.068, 0.324] |

The planned comparison of the two blocking conditions leaves the role of the direct links
unresolved.

**Descriptive accounting with intact attention (post hoc).** "Donor's cell" is the cell that
gave up the duplicated digit in the unedited donor; the unedited recipient changed the other.

| Which cell gave up the duplicated digit? | Full transfer | Matched random replacement |
|---|---:|---:|
| Donor's cell only | 26 | 10 |
| Recipient's cell only | 29 | 41 |
| Both | 1 | 5 |
| Neither | 18 | 18 |

The donor's cell gave up the digit 27 times under transfer and 15 times under random
replacement; the recipient's cell 30 and 46 times. The signed contrast is
((27 - 15) - (30 - 46)) / 74 = 0.378 over two directions per puzzle. Because the unedited
histories made opposite moves, weakening the recipient's preference could also make the donor's
cell more likely to change.

## Files

| File | Contents |
|---|---|
| `PILOT_PROTOCOL.md`, `CONFIRMATION_PROTOCOL.md` | The two analysis decisions, frozen before the corresponding outcomes; `*_protocol.sha256` record their hashes |
| `prior_excluded_ids.npy` | Earlier study IDs excluded from both draws |
| `pilot_records.npz` | The 64 pilot IDs, inputs, solutions and untreated displays |
| `pilot_summary.json` | Pilot counts and identities |
| `screen.npz` | The 512 confirmation IDs, inputs, solutions and untreated displays (history, update, puzzle, cell); per-puzzle counts over the four-by-four table (neither, wrong only, right only, both); the selected rows, conflict endpoints and digits, alternative edges and untreated choices |
| `intervention_records.npz` | Endpoint digits with axes puzzle, direction, transplant, edge condition, endpoint. Direction 0 has the fixed history as recipient and the Gaussian history as donor; direction 1 is the reverse. Transplant order: full, matched random. Edge conditions: intact, conflicting peers blocked, matched other peers blocked. Endpoints: initially wrong, initially right |
| `results.json` | The original analysis output: prespecified contrasts and numerical gates (maximum current-score change below 6.2e-7 with no digit flips; all 74 empty-mask control grids matched the native forward pass) |
| `reference_native_hybrid_validation.json` | The original check of the masked forward pass against the native update on the 148 edited inputs |
| `reference_results.json` | Reference values for the recount, including the descriptive accounting |
| `original_sources/` | `pilot.py`, `screen.py` and `intervene.py` as they ran; they refer to the research codebase and are not entry points |

## Names in the protocols

S1@44000 denotes training seed 1 at update 44,000. W1 and P27 label earlier message and
hidden-state transfer studies whose sampled puzzles were excluded here. P25 identifies the
procedure for matching a random vector to the donor's norm and angle. The pilot threshold of 8
of 64 was a practical decision about the number of eligible puzzles needed to proceed.

The puzzles come from [sapientinc/sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme).
