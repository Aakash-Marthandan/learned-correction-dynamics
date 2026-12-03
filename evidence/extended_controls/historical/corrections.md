# Historical corrections relevant to v2

### F08 — Training speed is timed before device synchronization [new, material]

In `tools/pretrain.py` the printed `steps_per_sec` is calculated before scalar extraction forces completion of asynchronous JAX work. `analyze_x5long.py` and the ladder readers consume that printed field. Independent elapsed timestamp intervals give:

| run | printed median steps/s | aggregate timestamp steps/s | observed step-time ratio to C7/C8 |
|---|---:|---:|---:|
| X5 | 273.43 | 99.51 | 0.0514 |
| C7 | 14.205 | 5.118 | ≈1 |
| C8 | 14.204 | 5.120 | ≈1 |
| W128 | 24.13 | 8.705 | 0.59 |
| W256 | 11.57 | 4.169 | 1.23 |
| SA128 | 9.48 | 3.415 | 1.50 |
| SA192 | 6.91 | 2.489 | 2.06 |
| SA256 | 2.91 | 2.093 | **2.45** |

Method: aggregate adjacent logged timestamp differences after warmup, exclude intervals after scheduled monitors/checkpoints and discontinuous step gaps. These are coarse wall-time estimates including ordinary logging, not a synchronized device benchmark or FLOP count. The SA256 **4.9×** claim is not supported; the corrected estimate is about **2.45×**. Training timing cannot be used as a direct measurement of per-iteration inference cost.

For X5, the 960k/50k total-budget ratio remains approximately **0.99** because the timing bias largely cancels between those two runs. Preserve that qualified observation; do not falsely declare the entire matched-time comparison invalid. Correct the absolute rates and synchronize a future benchmark before giving more precise efficiency claims. Historical frozen adjudication outputs stay unchanged, with this correction attached.

### F09 — The recipe is not TRM's optimizer “item for item” [new, material]

Our trainer uses Optax AdamW with global-norm clipping. The vendored official TRM trainer uses **AdamATan2** (`runs/field_ckpts/src/TRM_official/pretrain.py`). The earlier project record acknowledged a deviation; the recipe verdict's identity claim drops it. Credit inherited batch size, learning rate and other actual settings individually. Do not assert optimizer identity.

The ablation changes a bundle: batch, learning rate, examples processed, integrated decay, and the EMA/warmup timescales measured in examples. “Only this moves accuracy” is too strong when the rule merely labels other differences below a chosen threshold, with one training seed per arm. Use “Among the tested bundles, this was the one exceeding the campaign's accuracy threshold.” “The two levers buy selection, not accuracy” similarly overstates an unresolved accuracy contrast. No significance test or threshold proves an exact zero effect.

### F17 — The data split is cleaner than the revised limitations admit [verified correction]

The inspected and rerun symmetry audit found **zero equivalent pairs** under digit permutations, row permutations within bands, band permutations, corresponding column/stack permutations and transpose: 1,000 train versus 422,786 test; 512 monitor versus test; train versus monitor. Exact checks covered 14,516, 5,578 and 11 invariant-signature candidate pairs respectively. Twenty random transformed-puzzle selfchecks passed.

The independent reader also verified that every stored answer in the train, monitor and test arrays is a complete valid Sudoku and preserves its givens. This does not prove each puzzle has a unique solution, nor undo adaptive test use. Update §8's “not position symmetries” limitation and A8's status; it is an already completed check, not an optional missing one.
