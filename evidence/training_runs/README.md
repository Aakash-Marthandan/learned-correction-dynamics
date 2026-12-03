# Training replication and matched recurrence controls

This compact evidence bundle supports Section 3, Appendix A.8, Tables 22–23 and Figure 6, and cross-checks the three-run first-valid record behind Table 28. It contains puzzle-level observations, model configurations, checkpoint identities and selection records. The reader recomputes the reported statistics without model inference, external data or network access.

From the repository root, run:

```sh
python -m reproduce training_runs
```

NumPy and Python's standard library suffice. The paired bootstrap uses the original 20,000 draws and can take several minutes. `--check` compares every recomputed count, rate, contrast, interval and selected step against `reference_results.json`, with a numerical tolerance of 1e-8. The reference file was derived from the saved source reports; the reader derives results from the observations.

## Coverage

- **Three training seeds:** exact full-test outcomes at depths 16 and 64 for the submitted Attention 192 checkpoint and two further independently trained seeds. The reader recomputes each rate, their mean and their range. All use the full 422,786-puzzle test set; the mean depth-64 accuracy is 99.5884%.
- **Factorial:** complete 64-iteration correctness traces for the four matched one-state/two-state × dropout-off/on models, plus the submitted reference, on the same frozen 50,000-puzzle subset. The reader recomputes the depth-16 and depth-64 results, paired recurrence contrasts, interaction and seed-reference contrast, and counts temporary and terminal answer losses.
- **Depth comparison (Figure 6):** from the same matched-subset traces, the two-state-minus-one-state accuracy difference at every outer iteration from 1 to 64, without and with dropout; the first iteration at which the two-state model leads (5 and 9) and whether the lead persists to 64; and the number of puzzles each model solves at the first iteration.
- **First-valid cross-check:** for each of the three training seeds and both caps (16 and 64), the puzzles solved under first-valid stopping in `evidence/initialization_and_stopping/first_valid_caps.npz` equal the puzzles correct at that endpoint here.
- **Common decoded grid:** the frozen panel and its eligibility traces, followed by all six 24-iteration continuations for each pair. The reader reconstructs eligibility, counts solutions reached, and recomputes the receiver and source contrasts. The receiver contrast averages the two-state-minus-one-state difference over the two possible grid sources; the source contrast averages the two-state-grid-minus-one-state-grid difference over both receivers. The native-state continuations remain separate controls.
- **Checkpoint selection:** the scheduled validation records for the two additional two-state seeds reconstruct the chosen 44,000- and 48,000-update checkpoints. Selection ranks the scheduled checkpoints by depth-16 accuracy of the EMA weights on 512 validation puzzles, then by the accuracy of the raw weights, and then prefers the earliest step. Unscheduled restart snapshots are retained and marked, but excluded from selection. The other factorial checkpoints are identified by selected step and SHA-256.

The full-test and matched-subset executions are retained separately. They have small outcome differences on overlapping puzzles: at depths 16/64, seed 1 differs on 29/1 puzzles and seed 2 on 35/3. The script explicitly recounts both these disagreements and the net changes in correct counts. Full-test means use only the full-test records; factorial comparisons use only the matched-subset records.

## Array format and grouping

`training.npz` contains only numeric arrays. Exact correctness is stored losslessly as packed bits, with little-endian bit order. Decode with `numpy.unpackbits(..., bitorder='little', count=...)` along the final axis.

| Array | Shape after decoding | Order and meaning |
|---|---|---|
| `full_exact_packed` | 3 × 2 × 422,786 | Training seeds 0, 1, 2; depths 16, 64; canonical test-puzzle IDs 0 through 422,785. |
| `subset_exact_packed` | 6 × 50,000 × 64 | Submitted seed 0; two-state seed 1; one-state seed 1; two-state with dropout seed 1; one-state with dropout seed 1; two-state seed 2. The last axis is iterations 1–64. |
| `common_panel_ids` | 256 | Frozen panel in its original order. |
| `common_panel_exact_packed` | 4 × 256 × 8 | The four factorial models in the order above, omitting the submitted and seed-2 rows; iterations 1–8 from the common-grid eligibility execution. |
| `no_dropout_ids`, `dropout_ids` | 169, 149 | Eligible test IDs, preserving frozen-panel order. |
| `no_dropout_exact_packed`, `dropout_exact_packed` | 6 × eligible puzzles × 24 | Four common-grid combinations, then two native-state continuations; iterations 9–32. |

The four common-grid combinations are `(two-state receiver, two-state grid)`, `(one-state receiver, two-state grid)`, `(two-state receiver, one-state grid)`, `(one-state receiver, one-state grid)`. The final two rows are the native two-state and native one-state continuations. The common-grid arrays were reduced from the saved decoded grids by comparing every cell with the corresponding solution. A puzzle succeeds if it is exactly correct at least once during the continuation.

The 50,000 subset IDs are represented implicitly, without losing information:

```python
ids = np.sort(np.random.default_rng(20260822).choice(422786, 50000, replace=False))
```

The common-grid panel is reconstructed from the 567 subset puzzles unreached by all four factorial models through iteration 8, using `default_rng([20261112, 103]).permutation(ids)[:256]`. Pair eligibility then requires that neither model reached an answer through iteration 8 in the saved common-grid execution. Both filters are checked against the exported IDs.

## Resampling and provenance

Factorial intervals resample puzzles jointly across conditions using multinomial multiplicities. The 20,000 draws use `default_rng([20261112, 1])`, in chunks of 250; the seed-reference contrast uses stream `[20261112, 7]`. The two recurrence contrasts use 98.3333% percentile intervals; the interaction is given with both 95% and 98.3333% intervals. The seed-reference interval is 95%. The reader preserves the original ordering and random streams.

Common-grid intervals use 20,000 paired puzzle resamples and 98.75% percentiles. The no-dropout stream is `[20261112, 311, 1, 0]`; the dropout stream is `[20261112, 311, 0, 0]`. Receiver and source contrasts use the same resamples within each pair. These are puzzle-resampling intervals conditional on the evaluated checkpoints, not uncertainty intervals across training seeds.

`models_and_methods.json` provides the numerical training/model configurations, selection steps, checkpoint hashes, dataset hash and neutral source-record hashes. Paths and execution-machine identifiers have been removed. The seed-0 checkpoint is `checkpoints/attention_192.npz`; its packaged NumPy-file hash is recorded separately from the source checkpoint hash. The other five models are among the additional weights (`checkpoints/catalog.json`). Complete decoded grids and the dataset are not duplicated here. This addition supports saved-record recounts and selection checks; it does not retrain the additional models or rerun their inference.
