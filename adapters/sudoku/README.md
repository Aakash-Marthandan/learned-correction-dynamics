# Released Sudoku-Extreme models: TRM, CGAR and EqR

The paper compares its solvers with three released Sudoku-Extreme models, evaluated through this
repository's evaluator (Section 2.1; Appendix A.2.3). This adapter downloads their public weights,
converts them into our TRM cell and checks each conversion against the model's own PyTorch code.
Converted weights are not redistributed. The originals are MIT (TRM, CGAR) and Apache-2.0 (EqR)
licensed; see `third_party/NOTICE.md`.

| Tag | Released model | Pinned revision | SHA-256 of the file |
|---|---|---|---|
| `trmpub` | [alphaXiv/trm-model-sudoku](https://huggingface.co/alphaXiv/trm-model-sudoku), `step_32550_sudoku_epoch50k` | `3b85a564b4396a717ff2bf31e972298075784017` | `5a5e37d7…91ea4e` |
| `cgar` | [Kaleemullah/trm-cgar-sudoku](https://huggingface.co/Kaleemullah/trm-cgar-sudoku), `pytorch_model.bin` | `a9c3cfdf2aabfedc57267dd6c994e53a56392630` | `25abca25…6265e0` |
| `eqr` | [locuslab/EqR-model](https://huggingface.co/locuslab/EqR-model), `sudoku-extreme/eqr.pth` (EMA weights) | `89069c8c9c1e8a24c0c7e6404bc0a1a7507ab377` | `258b1f0a…920d26` |

The full hashes are in `convert.py`. The converter refuses any file that does not match.

## Setup

Use the PyTorch environment (`requirements.txt` plus `requirements-arc.txt`). Assets go under
`external/sudoku/` (git-ignored), or wherever `RR_SUDOKU_ASSETS` points.

```bash
A=external/sudoku
git clone https://github.com/alphaXiv/TinyRecursiveModels.git $A/src/TRM_alphaxiv
git -C $A/src/TRM_alphaxiv checkout 413f2f5c290e4091fda8efd73c7a2b3e329e1527
git clone https://github.com/locuslab/EqR.git $A/src/EqR
git -C $A/src/EqR checkout e993482666047339085333dfa3d502c1d958d204
hf download alphaXiv/trm-model-sudoku step_32550_sudoku_epoch50k \
  --revision 3b85a564b4396a717ff2bf31e972298075784017 --local-dir $A/checkpoints/trm_alphaxiv
hf download Kaleemullah/trm-cgar-sudoku pytorch_model.bin \
  --revision a9c3cfdf2aabfedc57267dd6c994e53a56392630 --local-dir $A/checkpoints/trm_cgar
hf download locuslab/EqR-model sudoku-extreme/eqr.pth \
  --revision 89069c8c9c1e8a24c0c7e6404bc0a1a7507ab377 --local-dir $A/checkpoints/eqr
python adapters/sudoku/extract_eqr.py $A/checkpoints/eqr/sudoku-extreme/eqr.pth
```

`extract_eqr.py` reads EqR's checkpoint with a restricted unpickler that accepts only the
listed tensor and configuration types. No library code from the file runs.

## Convert and check

```bash
python adapters/sudoku/convert.py --data data/sudoku_extreme_seed0_mon512.npz
python scripts/evaluate.py --ckpt external/sudoku/converted/eqr.npz --ema \
  --npz data/sudoku_extreme_seed0_mon512.npz --split test --t-total 64 --record-by-step \
  --batch 128 --out outputs/eqr_d64
```

For each model, `convert.py` writes `<tag>.npz` and `<tag>_port_check.json`. The check compares
their PyTorch float32 code with our JAX float32 on 64 rating-stratified test puzzles over 16
iterations from the same fixed start. For this check, both implementations choose the highest-scoring
of the nine digits at each cell. The comparison uses the recorded checks in `evidence/port_checks/`.

**Verified for this release:**

| Check | Result |
|---|---|
| Recorded check: puzzles, per-step correctness flags and logged metrics | Identical for all three models |
| Disagreement on whole-grid correctness at depth 16 | 3, 2 and 2 of 64 puzzles, as the paper reports |
| Converted weights against the conversion used for the paper | Identical, array for array |

## Conventions

- Token rows shift by one: their PAD 0 becomes our VOID 10, and their 1..10 become our 0..9.
- The puzzle prefix is their single 512-vector on prefix row 0.
- Heads are transposed, and their H_init / L_init buffers become parameters.
- EqR has no fixed start; its buffers are random draws. The conversion stores one
  truncated-normal draw (seed 20260907) as a labelled start.
- TRM and CGAR use λ = β = 0. EqR uses λ = 0.05 and β = 0.01; its noise applies at evaluation
  only with `--seg-noise-beta`.
- `conversion_template.json` supplies our TRM configuration, which the converter overrides per
  model, plus inert placeholders the evaluator expects.
