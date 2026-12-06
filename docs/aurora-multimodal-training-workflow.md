# AURORA multimodal training workflow

This manual GitHub Actions workflow connects the existing multimodal experiment runner to hosted CPU compute. It does not manufacture an approved dataset.

## Required inputs

Before running the workflow, the repository workspace must contain a reviewed corpus in these exact paths:

- `data/multimodal/manifest.json`
- `data/multimodal/staging/`
- `data/multimodal/intake-report.json`
- `data/multimodal/aaia-report.json`
- `data/multimodal/splits.json`

The AAIA report must contain exact-hash approvals for every sample. The intake report, manifest and split assignments must agree. Every included modality needs source-isolated train, validation and test samples. Keep private or restricted material out of a public repository; do not commit credentials or data you are not authorised to publish.

## Run

Open the [AURORA multimodal training workflow](../.github/workflows/aurora-multimodal-training.yml) in GitHub Actions and select **Run workflow**.

- **Launch = false** (default): runs preflight only; model weights do not change.
- **Launch = true**: explicitly launches the actual training loop only after the trainer rechecks AAIA receipts, exact file hashes, modality decoders and source-isolated splits.
- **Epochs**: choose a small value for the first CPU experiment.

The workflow uploads the experiment report and, only if training produced one, the best-validation checkpoint. Artifacts expire after 14 days. Raw dataset files and AAIA evidence packs are not uploaded by this workflow.

## Current first discovery run status

The first bounded discovery run found 4 dataset cards but staged only 3 text samples. ADIPE verified those 3 samples; AAIA blocked all 3 because rights, privacy, safety, quality, provenance and human-review evidence remain pending. Those samples are not eligible for training. The discovery workflow used a temporary directory and intentionally deleted its raw staging files after printing aggregate counts, so it did not create the files listed above.

Therefore, **do not select Launch=true yet**. First obtain a small, rights-cleared corpus, retain its provenance, complete the actual review evidence, run multimodal intake, and create source-isolated splits. If the required files are absent, this workflow stops before training. It never treats public availability or a dataset-card licence label as blanket permission.

## What a successful training run means

A successful run means the current small, randomly initialised AURORA multimodal research model completed the configured objectives and saved a checkpoint. It does not mean frontier-scale pretraining, a capable assistant, or proof of general intelligence. The first run is an engineering baseline; inspect validation and held-out test losses before planning a larger run.
