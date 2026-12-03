# Arithmetic comparison

The standalone counting tool reproduces the full account's dense-MAC comparison
from the six included weight shapes and SE-RRM's pinned official implementation.
It does not require SE-RRM weights or Sudoku data. With the `arc` optional
requirements installed (`requirements-arc.txt`: PyTorch, PyYAML, einops and pydantic):

```bash
git clone https://github.com/ml-jku/SE-RRM external/SE-RRM
git -C external/SE-RRM checkout 59ff163407fe217e5ddf44da520b67459fe3f4f9
python scripts/count_macs.py --se-rrm-source external/SE-RRM
```

Results are written to `outputs/compute_comparison.json`. The complete convention,
per-operation breakdown, GMACs per outer iteration and TMACs per puzzle are
recorded there. The tool checks SE-RRM's commit and clean tracked state, then
compares its closed-form count with hooks on one randomly initialized CPU
execution. This verifies shapes and repeated operations, not accuracy or speed.
A value-preserving attention output layout copy permits CPU execution.

One multiply-accumulate is one MAC. Counts include dense linear projections,
attention score/value contractions, masked entries that are computed, and
outer-step readouts. Nonlinearities, normalization, rotary operations, softmax,
elementwise arithmetic, memory traffic, training and hardware latency are
excluded. Outer steps differ between architectures. Comparator accuracy is
attributed to SE-RRM v1 Table 2, RoPE2D, not evaluated by this command.

`evidence/compute/reference.json` preserves the reviewed calculation and its
original source hashes. The portable calculation reproduces all model counts;
its local source paths/tool hash differ because it lives in this release.

The historical 64-puzzle public-port checks are copied under
`evidence/port_checks/`, with their original conversion/checking scripts as
archival source. They record D16 endpoint disagreements of 3/64 for TRM and
2/64 each for CGAR and EqR. These checks do not establish bitwise equivalence
or extrapolate to all puzzles; new conversion execution still requires the
original external checkpoints and data.
