# AURORA first unified corpus build

The first corpus expansion workflow stages a bounded target of **200 records** across the enabled sources in `configs/frontier-capability-corpus.json`.

- The global row cap is 200 records; each source can contribute up to 100 records, with later sources filling any remaining capacity.
- Each record retains dataset ID, source revision as resolved at run time, split, source row index, capability family, modality/task labels and content hash.
- The build uses streaming ingestion rather than bulk downloading source shards.
- Image/audio/video payloads remain metadata/references in this intake stage; this is not yet full binary-media ingestion.
- Rights, privacy and quality remain pending. Public access or a dataset-card licence claim is not automatically training approval.
- The workflow validates that the 200-record target was reached and uploads `aurora-first-unified-corpus-200`, containing `manifest.json`, `report.json` and the bounded row artifacts.

Run it from GitHub Actions → AURORA First Unified Corpus Build → Run workflow. The workflow also runs when its source configuration or ingestion implementation changes on `main`.

This is corpus staging, not a model training run. The next stage is exact-source/release review, media materialisation for eligible sources, source-isolated splits and explicit training receipts before the multimodal experiment runner can consume the records.
