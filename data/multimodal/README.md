# First AURORA training workspace

Place only source files that you have the right to use under this directory. Keep original files and provenance notes. Do not put private, confidential, scraped paywalled, or unlicensed material here.

## Smallest valid first run: text-only

Start with one modality (text) so the first experiment is tractable. The current source-isolated split validator requires each trained modality to have at least one sample in train, validation, and test, and it forbids one source group from crossing splits. For a text-only run, prepare samples from at least three independent source groups, then assign each source group wholly to one split. Three is only the structural minimum; more samples are strongly preferable.

For each record in manifest.json, supply:
- a unique sample_id
- a stable source_id grouping files from the same original source
- modality: text and media_type: text/plain
- a safe relative artifact_ref under staging/
- the exact file SHA-256 in content_sha256
- metadata: {encoding: utf-8}

## Required review and launch sequence

1. Run ADIPE to create a candidate review pack. It does not approve data.
2. Review each source's actual licence/permission, provenance, privacy, safety, quality and evaluation plan. Complete the AAIA evidence honestly; do not mark pending fields approved just to pass a gate.
3. Run scripts/run_learning_gate.py against the completed candidate file.
4. Run scripts/prepare_multimodal_batch.py with the exact manifest, staging root and AAIA report.
5. Create splits.json with one assignment per approved sample and source-isolated train/validation/test groups.
6. Run scripts/train_multimodal.py without --launch first. Fix every preflight error.
7. Only after reviewing the report and resource budget, repeat with --launch to change AURORA's weights.

The full commands and schemas are in docs/first-training-run-checklist.md, configs/multimodal-training-manifest.example.json, and configs/multimodal-splits.example.json.

## What the first run means

A successful first run proves that AURORA's current randomly initialised model can optimise the selected objective on this approved dataset and evaluate on a held-out split. It does not prove frontier-level reasoning, broad factual knowledge, or full competence in every modality. Begin with a small CPU experiment on a small corpus; larger runs need suitable compute.
