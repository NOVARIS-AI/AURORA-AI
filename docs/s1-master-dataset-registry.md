# AURORA S1 master dataset and source registry

## Purpose

`configs/aurora-s1-master-dataset-registry.json` consolidates the user's earlier
source collection and the newly supplied 20-lane Master Dataset Directory. It is
the discovery catalogue for S1; it is not a training manifest and grants no
training permission.

## Preserved source collections

- `user_master_directory`: 45 dataset/data-portal candidates supplied in the
  20-lane directory on 2026-12-07.
- `previous_user_supplied_sources`: 24 earlier GitHub repositories, websites,
  datasets, discovery portals, courses and model-architecture references.
- `existing_staged_corpus_sources`: the 10 sources already represented in the
  previous 500-row staging artifact.

Each entry records its provenance group so later additions do not overwrite or
silently replace earlier user-supplied sources. Duplicate content can be
deduplicated downstream while preserving all source-attribution records.

## S2 anchor strategy

The registry marks Text & Language, Code & Software, Images & Diagrams,
Audio & Speech, Mathematics, and Structured Data as S2 anchor candidates.
This is a sequencing proposal, not an instruction to train immediately.
Specialist science, biology, chemistry, geospatial, robotics, 3D, haptics and
other lanes remain in the catalogue for S3 expansion and evaluation planning.

Mixture weights are intentionally provisional. Do not adopt fixed percentages
until usable payload bytes/tokens, quality, rights, privacy, language balance,
and compute cost have been measured.

## Required workflow for each candidate

1. Resolve the exact dataset or repository identity, configuration, split and
   immutable revision.
2. Inspect the exact release's licence, attribution, restrictions, privacy,
   safety and provenance. A dataset card's short licence label is not enough.
3. Inspect the actual feature schema and verify whether binary media is present,
   externally referenced, gated, or omitted.
4. Classify the source for pretraining, supervised post-training, evaluation,
   implementation reference, or discovery only.
5. Stream bounded samples through the existing provenance-preserving frontier
   collector. Preserve sample/source IDs, content hashes and source revision.
6. Materialize binary media only through the existing approval-gated media
   materialization pipeline.
7. Create exact-sample rights receipts and source-isolated train/validation/test
   splits before any training manifest is created.

## Important corrections to the proposed one-off builder

The supplied starter script is a useful sketch, but it must not be used unchanged:

- Its hard-coded licence strings (for example, `Permissive`, `Apache-2.0`,
  and `CC-BY-4.0`) are claims, not verified evidence for every exact release
  or underlying asset.
- Its image branch saves binary images directly without using AURORA's existing
  four-gate approval-controlled media materializer.
- It does not pin dataset revisions, record exact sample/source hashes, or
  create source-isolated splits.
- It serializes all modalities into a text field, which loses typed payload
  semantics and alignment.
- Its `<think>` wrapper is not a requirement. AURORA must not require hidden
  chain-of-thought dumps; use task answers, concise rationales, verifiable
  derivations and outcome labels where appropriate.
- A single uniform JSONL parser is useful for provenance, but modality-specific
  payloads still need typed artifact references and dedicated decoders.

For these reasons, this implementation reuses
`aurora/frontier_corpus_stream.py` rather than creating a second downloader.
That collector resolves immutable Hugging Face revisions and keeps media payload
materialization separate.

## Validation

Run:

```bash
python scripts/validate_s1_dataset_registry.py
python -m unittest tests.test_s1_registry
```

The corpus GitHub Actions workflow validates the registry and places
`s1-registry-validation.json` beside each staged corpus artifact.

## Current status

All 45 new directory candidates and all 24 previous user-supplied references are
catalogued. All 45 candidates remain pending review and training-ineligible.
This registry validation does not mean the candidate datasets have been
downloaded, their IDs/licences independently verified, or their media payloads
materialized. The existing 500-row staging corpus remains a separate prior
artifact until a new workflow run produces and verifies its artifact.


## New dataset connection (2026-12-07)

The user-supplied starter-script sources are no longer registry-only. FineWeb-Edu is connected to `streaming_sources` with a pinned dataset revision (`253323d8a7b40c0ca715cf115deab59a5fb92a0d`) and a bounded 50-row intake allowance; its declared ODC-By 1.0 terms and Common Crawl terms are recorded, while all four training approvals remain pending. The corpus workflow cap is raised to 750 so the added source is not starved by the existing 500-row ceiling. The Stack Smol remains explicitly disabled because its repository requires acceptance of access terms and per-file original-license handling. The Cauldron `ai2d` subset and WikiTableQuestions are catalogued in the stream config but disabled pending subset-level rights and exact identity/licence review respectively. No new source is training-approved.


## Full-catalogue review ledger

The source-review ledger now accepts both the staged corpus manifest and this
registry. It records staged dataset revisions separately from discovery-only
catalogue entries, including the new 45-candidate directory, the earlier
user-supplied references, and the existing staged-source catalogue. Catalogue
entries are explicitly marked as not staged, pending review, and
training-ineligible. This gives reviewers one inventory without pretending that
every listed item has been downloaded or cleared.

Generate it with:

```bash
python scripts/create_source_review_ledger.py \\
  --manifest data/frontier-corpus-stream/manifest.json \\
  --registry configs/aurora-s1-master-dataset-registry.json \\
  --output data/frontier-corpus-stream/source-review-ledger.json
```

The ledger is an administrative queue only. It cannot grant rights, privacy,
quality, or training approval.
