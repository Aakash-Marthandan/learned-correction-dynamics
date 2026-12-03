# ARC-AGI

Section 7 and Appendices A.4 and A.13 use three kinds of ARC evidence, with different standing:

- **Primary.** Released models: alphaXiv's ARC-AGI-1 TRM.
- **Diagnostic.** FPRM's released weights under a reconstructed task-ID mapping, which is not
  certified.
- **Supporting.** Our earlier ConceptARC answer-canvas models A and B.

## Recount

```bash
python -m reproduce main_results arc_boundary arc_followups
```

Response transfer in the released TRM (Appendix A.13, Table 30) is recounted by
`python -m reproduce response_transfer`.

These need only NumPy: no network, PyTorch, JAX or model weights.

- **What they check.** They verify the manifest, the per-run output manifests, every recorded
  query and example identity, row uniqueness and archive completeness. They decode every saved
  token array against `evidence/arc/model_data/test_puzzles.json` and check the original
  correctness flags. Then they recompute the temporal, paired and selection outcomes. Equal
  selector scores keep the earliest draw.
- **How references are used.** Reference values are compared only at the end. They are never
  inputs.

| Record | Population and observations | Recount |
|---|---|---|
| Released TRM | 419 queries from 400 tasks: depth-16 trajectories, eight endpoint restarts, demonstration fit and state transfer | Saved flags and decoded predictions |
| TRM depth extension | 419 fixed depth-64 trajectories; eight fresh depth-64 Gaussian starts on 40 predetermined queries | 47,296 predictions |
| FPRM | 40 queries × 4 starts and 150 demonstrations, for each of two solver margins; 150 reassigned-ID demonstrations | 397,126 predictions |
| TRM readout edit | 40 queries: natural depth 16, an immediate readout edit, three depth-8 continuations | 1,640 predictions |
| ConceptARC A / B | Two checkpoints, 48 tasks and 144 queries each: 32 endpoint starts and supplied-answer retention | Saved per-query flags |
| Query summary | One row per query: demonstration fit, 64 fixed-start readouts, the eight original endpoints with their residuals and, for 40 queries, eight fresh starts (`evidence/arc/queries.jsonl`) | Rebuilt from the records above, then counted (`reproduce/arc_queries.py`, in `arc_boundary`) |

**Query coverage (Section 7).** Among the eight original Gaussian endpoints, 125 queries are
always correct, 283 never and 11 mixed; only those 11 admit a choice that changes correctness.
With the fixed trajectory's first 16 grids, the pool covers 146 of 419 queries and misses 273.

**The released TRM.** The fixed depth-64 extension reproduces all 6,704 original depth-16
correctness flags: 128 queries correct at the end and 138 ever correct. Nothing new succeeds
through depth 64, while 47 wrong grids keep changing after depth 16. In the 40-query bank,
selection improves from 12 to 13 as starts go from 1 to 8. All-step coverage is 14 of 40.

**FPRM.** First-start query counts are 12, 18 and 16 at steps 16, 32 and 64. All 20
ever-correct queries were discovered by step 12, so later gains recover earlier answers.
Reassigning task IDs reduces demonstration fit from 140 to 13 of 150. These facts neither
certify the historical task-ID map nor establish latent convergence.

## Fresh inference on the released models

Install `requirements.txt` and `requirements-arc.txt` (PyTorch). Assets go under `external/arc/`
(git-ignored), or wherever `RR_ARC_ASSETS` points, with the layout `src/TRM_alphaxiv/` and
`checkpoints/trm_arc1/`:

```bash
mkdir -p external/arc/src external/arc/checkpoints/trm_arc1
git clone https://github.com/alphaXiv/TinyRecursiveModels.git external/arc/src/TRM_alphaxiv
git -C external/arc/src/TRM_alphaxiv checkout 413f2f5c290e4091fda8efd73c7a2b3e329e1527
hf download alphaXiv/trm-model-arc-agi-1 step_259320_arc_ag1_attn_type_h3l4 \
  --local-dir external/arc/checkpoints/trm_arc1
```

The checkpoint's SHA-256 is
`98ec606e68ac1448bdd60c3dcbca9666f3d183b8debde46f33b202f32db273a1`.
`evidence/arc/model_data/` holds the exact canonical task IDs, input tokens, query labels and
demonstration pairs. Regenerating augmented training data could change task-ID assignment, and
is unnecessary.

```bash
python experiments/arc/run.py --model trm_arc1 --mode cold --set all \
  --D 16 --batch 16 --device mps --dtype fp32 --out outputs/arc_cold
python experiments/arc/run.py --model trm_arc1 --mode draws --set all \
  --D 16 --k 8 --batch 16 --device mps --dtype fp32 --out outputs/arc_draws
python experiments/arc/run.py --model trm_arc1 --mode retain --set all \
  --D 16 --batch 16 --device mps --dtype fp32 --out outputs/arc_demos
python experiments/arc/depth_extension.py --out outputs/trm_depth64
python experiments/arc/readout_retention.py --out outputs/trm_readout
```

**The modes of `run.py`.**

| Mode | What it does |
|---|---|
| `cold` | Fixed initialization, 16 observed iterations, canonical identity view |
| `draws` | Eight Gaussian starts with standard deviation 1; reports both oracle coverage and the residual-selected answer |
| `retain` | Solves the demonstrations, then carries the final demonstration state into the query. The historical name is kept, but this is not answer-injection retention |

**Settings.**

- The original runs used Apple's MPS backend in float32 with batch 16.
- `--device cpu` makes a new numerical replication.
- `--set smoke5 --D 2` is a quick check, not a benchmark.
- The depth and FPRM runners keep the original MPS requirement.

**Verified for this release.** `run.py --mode cold` reproduced the saved records exactly on the
first 32 queries: every per-step correctness flag and token accuracy, and halting scores within
1e-4. The run used MPS, float32, batch 16 and PyTorch 2.14.0, from a fresh environment built
from the pinned requirements.

### FPRM

Keep the TRM assets above for the data adapter, then:

```bash
mkdir -p external/fprm
git clone https://github.com/nilskiKonjIzDunava/fprm.git external/fprm/source
git -C external/fprm/source checkout 1f266ec8cadbc0578dedbae5a760cf3829c95e48
hf download fixed-point-reasoners/fprm arc1/step_518071 \
  --revision 0f20ef7cf2c0f444d9549a9372ce6f0e5adf637e --local-dir external/fprm/download
cp external/fprm/download/arc1/step_518071 external/fprm/step_518071
python experiments/arc/fprm_followup.py --out outputs/fprm_followup
```

**What the runner fixes.** `RR_FPRM_ASSETS` may override `external/fprm`. The runner:

- checks the pinned source revision and checkpoint SHA-256;
- uses the bundled Hub wrapper and configuration;
- changes only the declared patience-improvement margin between the paired arms.

It does not select solver settings by test accuracy. Stopping is decided per batch, so batch
composition is part of the protocol.

**What these runs are not.** They are identity-view diagnostics, not the published augmented
pass@2 pipelines.

**The FPRM task-ID mapping.** No historical task-to-row map was found in the model's Hub
inventory, official code, releases, issues or discussions. `fprm_release/provenance_search.json`
records what was checked. Resolving it requires an author-released identifier map bound to
`step_518071`, or the exact ordered training inputs. Until then, every FPRM result carries the
diagnostic qualification.

## ConceptARC models

The ConceptARC A/B configurations, observations, population and historical executors are in
`evidence/arc/supporting/`. Their weights are among the additional weights
(`conceptarc_model_a.npz`, `conceptarc_model_b.npz`); see [MODELS.md](MODELS.md).

`native_source_sha256.json` pins the original checkpoint bytes and the model and fitting sources.
Fresh task-vector fitting also needs the ConceptARC task data and the original fitting code; it
is not part of the recount.

## Interpretation and provenance

**Interpretation.**

- **Exactness.** It compares cropped predicted and target grids, including dimensions.
- **Counting.** Task and query counts differ: 400 tasks have 419 query rows. Demonstration
  statistics are counted once per task, and query accuracy is conditioned on the task's fit.
- **Task embeddings.** The released checkpoint learned task embeddings during training, which saw
  the evaluation tasks' demonstrations.
- **Scope.** The demonstration-fit association supports a bounded comparison of finite dynamics.
  It does not establish that depth is irrelevant for ARC or that a rule-learning bottleneck has
  been causally isolated.

**Provenance.** `evidence/source_manifest.json` records the original path and hash of every copy
and export. Paths prefixed `archive:` identify the producing workspace, not runtime dependencies.

- `original_output_sha256.json` keeps each original output inventory, and `output_sha256.json`
  hashes the released files.
- `execution_source_sha256.json` pins the 76 original ARC execution dependencies, including
  external code and checkpoints.
- `reference/` holds the reviewed calculations that the recounts are compared with.
