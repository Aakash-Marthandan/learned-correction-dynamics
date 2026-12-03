# Checkpoints

The six benchmark models of the paper, exported as array-only `.npz` files (selected EMA weights):

| File | Model | Training seed | Selected update |
|---|---|---:|---:|
| `attention_128.npz` | Attention 128 (0.62M parameters) | 0 | 42,000 |
| `attention_192.npz` | Attention 192 (1.06M) | 0 | 40,000 |
| `attention_256.npz` | Attention 256 (1.97M) | 0 | 46,000 |
| `mlp_192_seed0.npz`, `mlp_192_seed1.npz`, `mlp_192_seed2.npz` | MLP 192 (0.79M) | 0, 1, 2 | 46,000 |

Load them with `recursive_reasoning.checkpoints.load_weights`, or pass them to `scripts/evaluate.py`.
Their recipes are in `configs/`.

**Additional weights.** `python scripts/download_artifacts.py weights` adds 55 more checkpoints
under `checkpoints/<group>/`:

- Attention 192 seeds 1 and 2;
- the two-state / one-state × dropout comparison;
- the 38-checkpoint MLP 192 series;
- our TRM and earlier Attention 256 recipe runs;
- the TRM-cell control;
- MLP 384;
- the two ConceptARC models.

`catalog.json` lists every file with its SHA-256 and the SHA-256 of its source training
checkpoint. See [docs/MODELS.md](../docs/MODELS.md).
