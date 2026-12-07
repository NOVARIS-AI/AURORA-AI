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


## 300-record expansion (v2)

The intake now samples enabled sources in round-robin order rather than exhausting one source before moving to the next. This keeps a large text source from consuming the entire global quota before audio, image/document, science, or other capability sources are sampled. The report now includes counts by capability family, declared modality, and source, plus the set of families and modalities actually represented.

Source repairs in this iteration:
- AI2 ARC now explicitly selects the `ARC-Challenge` configuration.
- The failed Common Voice 17.0 entry was replaced for this trial with the public `facebook/voxpopuli` English (`en`) training configuration, providing a speech/audio lane. The exact dataset card and release terms still require review before training.
- FineVideo remains enabled as a video candidate but may still fail if repository access or current dataset conditions require additional authorization. No access restriction is bypassed.

The GitHub Actions workflow now targets up to 300 rows (50 per source) and validates that audio is represented in the staged source metadata. The exact final count, source successes, and modality/family coverage must be read from the v2 run report; a declared audio modality is not proof that decoded audio bytes have been materialized. This streaming pass still stores bounded JSON records and media metadata/references, not raw image/audio/video payloads.

The earlier 200-record artifact remains preserved as the v1 baseline. V2 is a separate artifact named `aurora-first-unified-corpus-300-v2`. Training remains disabled until rights, privacy, quality, and training-use gates are independently cleared.
