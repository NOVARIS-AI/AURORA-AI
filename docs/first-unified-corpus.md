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


## Expanded modality lanes (v4)

The source register now adds:
- **Music/audio:** `ParitKansal/marsyas-gtzan` for music genre and audio representation records.
- **Video:** `Sierkinhane/ucf101` for video/action understanding.
- **Geospatial + imagery:** `isaaccorley/GeoPathfinder` for satellite-image spatial reasoning (dataset card declares CC-BY-4.0).
- **Biological sequences:** UniRef100 is added to the candidate register for protein sequence coverage (CC-BY-4.0 is declared by the surfaced Hub card; underlying source terms still need review).
- **3D geometry:** HYVE point-cloud datasets are catalogued, with per-subdataset licence review required.
- **Graphs:** GraphInfer is catalogued for graph-structured reasoning.
- **Sensors:** UCI smartphone activity sensor records are catalogued for time-series/sensor coverage.

The VoxPopuli streaming source was removed from the automated build after its HTTP streaming reader triggered a native thread shutdown crash in the first v2 attempt. It is replaced by a smaller music/audio dataset for the next bounded test. The streamer now explicitly closes source iterators on exhaustion, source errors, per-source caps and global-cap exit.

The new workflow targets up to 500 records with round-robin sampling and retains the 200-record baseline artifact. The report's observed modality counts—not the configured source labels—remain the authority for what actually staged. The pipeline still omits binary media payloads; audio/video/image/3D content is not yet materialized into training-ready tensors. Graph, sensor and 3D candidates remain catalogue-only until their data adapters and source-specific terms are verified. All rights/privacy/quality/training gates remain closed.


The active source list now also includes:
- **Protein biology:** `ConvergeBio/uniref100`, a large protein-sequence corpus whose dataset card declares CC-BY-4.0. The underlying UniProt terms still require verification.
- **Sensor/time-series:** `aidlab-wearables/AIDLAB-HAR`, a compact inertial-sensor activity dataset whose card declares CC-BY-4.0.

The v4 workflow raises the bounded target to 500 rows. This broadens staged *representations and metadata* across text, code, math, image/document, audio/music, video, geospatial, biological sequence, and sensor/time-series families. It does not mean all those raw media types have been decoded or converted into training tensors yet.


### Media stream handling update

Audio and video dataset columns are now cast to lazy, non-decoded feature representations during metadata staging. This avoids eagerly decoding media just to build a provenance manifest and preserves media paths/references for a later dedicated materialization stage. An additional English speech source (`PolyAI/minds14`) is registered; its card reports a non-commercial Creative Commons licence, so it is not automatically eligible for commercial training. Workflow output now prints each source's status/error and observed audio/video counts instead of assuming that configured modality labels prove a source actually contributed.


### Per-record media reference bridge

Each staged manifest record now carries a `media_assets` list and a `media_payload_status`. This captures public media URLs, hashes/byte lengths for inline binary fields without retaining the bytes, and explicit metadata-only placeholders for declared image/audio/video modalities. Local runner/cache paths are deliberately omitted. This is a provenance/reference bridge, not media decoding or materialization; downstream modality-specific loaders must fetch only rights-cleared assets and convert them into validated tensors.
