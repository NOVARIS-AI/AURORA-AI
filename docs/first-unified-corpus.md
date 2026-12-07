# AURORA first unified corpus build

The first corpus expansion workflow targets **200 records** across the enabled sources in `configs/frontier-capability-corpus.json`.

- The global row cap is 200 records and the per-source cap defaults to 50, allowing multiple sources and capability families to contribute before the global cap is reached.
- Each record retains dataset ID, source revision as resolved at run time, split, source row index, capability family, modality/task labels and content hash.
- The build uses streaming ingestion rather than bulk downloading source shards.
- Image/audio/video payloads remain metadata/references in this intake stage; this is not yet full binary-media ingestion.
- Rights, privacy and quality remain pending. Public access or a dataset-card licence claim is not automatically training approval.
- The workflow validates that the 200-record target was reached and uploads `aurora-first-unified-corpus-200-balanced`, containing `manifest.json`, `report.json` and the bounded row artifacts.

Run it from GitHub Actions → AURORA First Unified Corpus Build → Run workflow. The workflow also runs when its source configuration or ingestion implementation changes on `main`.

This is corpus staging, not a model training run. Source failures are recorded explicitly; the build must not disguise missing modalities as collected data. The next stage is exact-source/release review, media materialisation for eligible sources, source-isolated splits and explicit training receipts before the multimodal experiment runner can consume the records.
