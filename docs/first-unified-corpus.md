# AURORA first unified corpus build

The first corpus expansion workflow targets **200 records** across the enabled sources in `configs/frontier-capability-corpus.json`.

## Verified first 200-record pack

GitHub Actions run `47781176949` completed successfully and uploaded artifact `aurora-first-unified-corpus-200-balanced`.

| Source | Records | Capability coverage |
|---|---:|---|
| AI-MO/NuminaMath-CoT | 50 | Mathematical reasoning |
| HuggingFaceH4/CodeAlpaca_20K | 50 | Coding and explanations |
| HuggingFaceM4/OBELICS | 50 | Interleaved image/document understanding records |
| HuggingFaceH4/ultrachat_200k | 50 | Dialogue and instruction following |
| **Total** | **200** | **4 successfully staged sources** |

Seven sources were attempted. FineVideo was gated and required authentication; Common Voice's configured release/split did not expose data files to this streaming request; AI2 ARC requires an explicit config such as `ARC-Challenge` or `ARC-Easy`. These failures are retained in the report rather than silently replaced.

## Pipeline behaviour

- The global row cap is 200 records and the per-source cap defaults to 50, allowing multiple sources and capability families to contribute before the global cap is reached.
- Each record retains dataset ID, source revision as resolved at run time, split, source row index, capability family, modality/task labels and content hash.
- The build uses streaming ingestion rather than bulk downloading source shards.
- Image/audio/video payloads remain metadata/references in this intake stage; this is not yet full binary-media ingestion.
- Rights, privacy and quality remain pending. Public access or a dataset-card licence claim is not automatically training approval.
- The workflow validates that the 200-record target was reached and uploads `aurora-first-unified-corpus-200-balanced`, containing `manifest.json`, `report.json` and the bounded row artifacts.

Run it from GitHub Actions → AURORA First Unified Corpus Build → Run workflow. The workflow also runs when its source configuration or ingestion implementation changes on `main`.

This is corpus staging, not a model training run. The 200 records span four sources, but they do not yet constitute complete multimodal training data: OBELICS image payloads are still metadata/references, and audio/video source access remains unresolved. The next stage is to repair the source configs/access, materialise media for eligible sources, create source-isolated splits and explicit training receipts before the multimodal experiment runner can consume the records.
