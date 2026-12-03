# Attribution and licenses

Original contributions in this repository are distributed under the root MIT
license. That license does not replace upstream licenses or dataset terms.

- The recursive training structure and TRM port draw on Samsung's
  [TinyRecursiveModels](https://github.com/SamsungSAILMontreal/TinyRecursiveModels).
  Its MIT notice is preserved in `TRM_MIT.txt`. The inspected source revision
  is `c01103738605ba39d1430519b1ee0c62f4c707f8`.
- The damped/noisy update and training conventions draw on
  [EqR](https://github.com/locuslab/EqR), revision
  `e993482666047339085333dfa3d502c1d958d204`.
  Its Apache 2.0 license is preserved in `EqR_APACHE_2.txt`. The adapted
  recursive port (`src/recursive_reasoning/trm_cell.py`) and segmented update
  (`src/recursive_reasoning/training.py`) retain the upstream Apache 2.0 obligations as well
  as the TRM MIT notice. They have been ported to JAX, with Sudoku-specific
  interfaces, anchor training and the changes recorded in the provenance file.
- [HRM](https://github.com/sapientinc/HRM) is a methodological predecessor;
  its Apache 2.0 notice is retained in `HRM_APACHE_2.txt` for the shared
  recursive training lineage.
- The digit-field representation and spatial/symbol attention follow
  [SE-RRM](https://arxiv.org/abs/2603.02193). The digit-field implementation
  is integrated into this repository's recurrent cell and training recipe;
  this release does not claim to originate those architectural ideas.
- Optional ARC inference uses [alphaXiv/TinyRecursiveModels](https://github.com/alphaXiv/TinyRecursiveModels)
  at revision `413f2f5c290e4091fda8efd73c7a2b3e329e1527` and the
  [public ARC-AGI-1 model](https://huggingface.co/alphaXiv/trm-model-arc-agi-1).
  Its model card is included. Obtain the upstream code and weights separately;
  their licenses apply. The adapter (`adapters/arc/`) and runners
  (`experiments/arc/`) are modified for portable paths and the h3l4
  identity-view protocol.
- The Sudoku comparison models are converted from their public releases by
  `adapters/sudoku/`, which downloads them at pinned revisions and does not
  redistribute them: alphaXiv's [TRM Sudoku model](https://huggingface.co/alphaXiv/trm-model-sudoku)
  (MIT), [CGAR](https://huggingface.co/Kaleemullah/trm-cgar-sudoku) (MIT) and
  [EqR](https://huggingface.co/locuslab/EqR-model) (Apache 2.0; code at the
  EqR revision above). Their own licenses apply to the downloaded weights.
- Sudoku examples originate from
  [sapientinc/sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme),
  assembled from the Sudoku community sources identified on its dataset card.
  The dataset card does not specify a dataset license, and the root MIT
  license grants no rights to these data. This release does not redistribute
  the dataset or its splits: `scripts/prepare_data.py` and the scripts beside
  it rebuild the splits from the public CSVs, checked against
  `evidence/split_manifest.json`. The per-experiment records in `evidence/`
  keep the questions and solutions of the puzzles each experiment analysed,
  as needed to recount its results. The full archive withholds its three
  files that hold the complete test split; `scripts/restore_withheld.py`
  rebuilds them from the public CSVs.
- ARC examples originate from [ARC-AGI](https://github.com/fchollet/ARC-AGI).
  Their upstream license is retained alongside this notice.

No upstream model weights are silently covered by the root license. The six
included selected checkpoints are this project's trained models. Published
comparators and native public-checkpoint evaluations are labeled separately
from them throughout the documentation.

## FPRM and ARC scoring

The FPRM checkpoint wrapper and configuration in `evidence/arc/fprm_release/`
are copied from [fixed-point-reasoners/fprm](https://huggingface.co/fixed-point-reasoners/fprm)
at revision `0f20ef7cf2c0f444d9549a9372ce6f0e5adf637e`, whose model card
specifies MIT. `FPRM_MIT.txt` preserves the authors' notice from their official
training branch at `4fd7ab116b1361c4fb040b26b270f19a3d5319b4`. It also credits
the TRM/HRM lineage. The execution dependency remains the recorded older
revision `1f266ec8cadbc0578dedbae5a760cf3829c95e48`; the license retrieval
revision is not substituted for that runtime. FPRM weights are downloaded
separately and retain upstream terms.

`src/recursive_reasoning/arc_decode.py` is an independent, vectorized implementation of the
origin-anchored maximum-area crop used by alphaXiv/TRM, including its first-height
tie rule and empty-grid behavior. The convention is credited in its docstring;
no model library is needed for offline scoring. ARC task content retains its
upstream Apache 2.0 terms.
