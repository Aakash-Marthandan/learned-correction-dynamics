# Provenance

This repository releases the code supplement reviewed with the paper. It reorganizes that
supplement, aligns it with the arXiv edition, and extends it with:

- additional weights;
- the full archive of September 2026;
- a converter for the released Sudoku models;
- support for every architecture variant the paper reports;
- the observations, readers and runner for the analyses added in the arXiv edition.

## From the reviewed supplement to this repository

**The starting point.** The reviewed supplement (`supplementary_code.zip`, SHA-256
`62c784e5f8b77661cff8bdd9af65f8b13957d0dcc94a4b176f17c8bb11358852`, 961 files) has two layers:

- the original submission package (887 files);
- the compact observations and recounts added for the revised paper.

**What changed in this repository.**

- **Layout.** Code moved into one package (`src/recursive_reasoning`). User entry points went to
  `scripts/`, recounts to `reproduce/`, inference runners to `experiments/`, and released-model
  adapters to `adapters/`.
- **Evidence folders.** Folders with review-period names were renamed after what they hold. Their
  bytes are unchanged.
- **Map of moved files.** `evidence/provenance/reviewed_paths.json` maps every moved file to its
  path in the supplement.
- **Kept records.** The supplement's own manifests and its export record are kept as
  `evidence/provenance/{reviewed_supplement_manifest, submitted_supplement_manifest, review_export}.json`.
- **The manifest.** `MANIFEST.json` lists every file with its size and SHA-256 and, where it
  derives from the supplement, its path and hash there. `scripts/verify_release.py` checks both.
- **Code changes.**
  - Imports and paths were adapted to the new layout.
  - The one-state recurrence and training-only attention dropout used by the width-192 comparison
    were ported, off by default and bit-exact when off.
  - A writer for the weight format was added.
- **Additions.**
  - the arXiv-edition analyses described below;
  - training recipes for the additional width-192 runs;
  - a builder for the 10,000-puzzle validation pool, previously only an archived source;
  - the Sudoku model converter, promoted from the archived executors in `evidence/port_checks/`.

**Recount checks.** All recounts give the same results as on the reviewed supplement; see
[VERIFICATION.md](VERIFICATION.md).

## From the arXiv edition's ancillary files

The arXiv source package carries ancillary files (`anc/`): data and readers for the results
named in its reproducibility statement. `evidence/provenance/arxiv_ancillary_manifest.json`
lists each ancillary archive and every file inside it with its SHA-256, and
`evidence/provenance/arxiv_paths.json` maps the 35 repository files taken from them to their
origin. `MANIFEST.json` records that origin for each, and `scripts/verify_release.py` checks it.

- **Byte-identical (21 files).** The natural-conflict protocols, records, results and original
  scripts; the three-run first-valid record (`first_valid_caps.npz`); the published reference
  values for training runs, initialization and ARC queries; the ARC query summary and its source
  hashes; and the training-run model record.
- **Adapted (14 files).** The added readers in `reproduce/`, the natural-conflict runner and
  operations, the figure scripts and two READMEs: paths, entry points and wording were adapted to
  this repository; the computations are unchanged.
- **Already here.** Where the ancillary files repeat data from the reviewed supplement (transfer,
  replay and training observations), the repository keeps its own byte-identical copies. The
  published restart bank and initialization arrays are rebuilt here from the archived records
  instead of being stored twice.

**One addition from the research records.** The width-128 cooperation follow-up in A.9 has no
ancillary file. `evidence/messages_and_cooperation/cooperation_128_followup.npz` is a compact
export of its registered record (SHA-256 `6f32eb7b…`, identified in full in the adjacent
`.protocol.json`), in the format of the other cooperation files. The export reproduces every
registered estimate and interval.

## Evidence identities

`evidence/source_manifest.json` and the provenance files inside each evidence folder record:

- each observation's original source path and SHA-256;
- any transformation applied on export.

Adjacent `.protocol.json` files keep the original evaluation settings; missing historical runtime
fields are not invented. Source paths are identifiers in the research archive, not runtime
dependencies.

**The original sources.** Producer scripts kept under `original_sources/` folders document
exactly what ran. They refer to the research codebase and are not standalone entry points.

## The compact evidence and the full archive

`evidence/` is compact. It keeps the inputs of every recount, with array values unchanged, but
omits two things:

- the raw attention logits, and some per-puzzle arrays that no recount uses;
- two prepared copies of the dataset, and the training, monitor and test questions of the reviewed
  supplement's `split_questions.npz`. The split audit now reads them from data you prepare from
  the public CSVs, checked against `split_manifest.json`.

The full archive, a release asset, is the complete evidence package archived on 25 September 2026.
It keeps its original code layout and tools, and its manifest is the one recorded by the export. `evidence/provenance/review_export.json` records, for each compacted file:

- the original SHA-256;
- the members kept;
- the members omitted.

Logit decoding was checked against stored correctness before the logits were omitted. The
full-logit analyzers recheck that decoding; see [REPRODUCTION.md](REPRODUCTION.md).

## Weights

**The benchmark checkpoints.** The six checkpoints in `checkpoints/` are the selected EMA weights,
exported bit for bit from their training checkpoints into the array-only format.
`evidence/models.json` records each one's source checkpoint SHA-256.

**The additional weights.** The 55 additional weights were exported with the same encoding,
validated on the six. Each file's metadata carries its source checkpoint's SHA-256, and
`checkpoints/catalog.json` lists them. Optimizer states and the other intermediate training
checkpoints are not released.

## Third-party material

`third_party/` keeps upstream licenses and notices, including the model card of the released ARC
TRM.

The adapters fetch third-party code and weights from pinned public sources and check their
hashes. Converted or downloaded third-party weights are not redistributed. These comparison
models are:

| Model | License |
|---|---|
| alphaXiv TRM | MIT |
| CGAR | MIT |
| EqR | Apache-2.0 |
| FPRM | MIT |

## Outside this repository

The following are kept outside this repository:

- the research codebase: its experiment orchestration, cloud tooling and records of development;
- the manuscript sources;
- results not reported in the paper.
