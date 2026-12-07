# AURORA first unified corpus build

This workflow creates the first bounded, multi-source corpus staging artifact from the enabled sources in `configs/frontier-capability-corpus.json`.

- It samples at most five rows per enabled source by default.
- Each row keeps dataset ID, source revision as resolved at run time, split, source row index, capability family, modality/task labels and content hash.
- Image/audio/video payloads are not materialised by this first pass; media fields remain metadata/references.
- Rights, privacy and quality remain pending. Public access or a dataset-card licence claim is not automatically training approval.
- The workflow uploads `aurora-first-unified-corpus`, containing `manifest.json`, `report.json` and the bounded row artifacts.

Run it from GitHub Actions → AURORA First Unified Corpus Build → Run workflow. The workflow also runs when its source configuration or ingestion implementation changes on `main`.

This is the first real corpus staging pack, not a model training run. The next stage is exact-source/release review, media materialisation for approved sources, source-isolated splits and AAIA receipts before the multimodal experiment runner can consume it.
