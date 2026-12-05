# Dataset Curation Engine v1

AURORA's Dataset Curation Engine is the next step after the append-only dataset registry and before training-data preparation. It operates only on local files that have already been registered.

## Run it

Register source files first with the dataset registry. Then curate the intended splits:

```bash
python scripts/curate_dataset.py \
  --registry data/manifest.jsonl \
  --output-dir data/curated \
  --splits train,validation,test
```

The output directory contains:

- `train.txt`, `validation.txt`, and `test.txt`: normalised documents separated by blank lines.
- A matching `*.manifest.jsonl` file for each split, with document IDs, source IDs, original dataset hashes, source line positions, provenance and rights-review status.
- `curation-report.json`: policy, source summaries, split counts and exact duplicate links.

Only selected splits are written. If a split is absent from the registry, its output is an empty file and manifest; this does not create training data.

## Processing rules

1. Verify every registered source against its original SHA-256 hash. Changed files are rejected and must be audited and registered again.
2. Decode strictly as UTF-8.
3. Treat blank-line-separated paragraphs as document units; collapse repeated whitespace and normalise non-breaking spaces.
4. Deduplicate exact normalised documents within a split while retaining duplicate source links in the report.
5. Reject exact document matches found across selected splits. The operator must resolve source-level split assignment; the engine never silently moves records.
6. Preserve document-to-source provenance in JSONL manifests.

## Explicit non-capabilities

Version 1 does not download or crawl websites, inspect external licences, approve copyright or terms of service, detect personal or unsafe information, identify language or domain, perform semantic deduplication, assess factual quality, or verify claims. It does not connect to AI providers. A clean output is not automatically suitable for training.

Every curated document retains its source rights-review state and is marked `training_eligibility: not_assessed`. A registry record marked pending human review remains pending. Complete metadata is not proof of permission.

## Next research stages

Future stages can add reviewed source adapters, language/domain classifiers with confidence and audit trails, near-duplicate detection, quality screening, provider-assisted review with recorded model/version/prompts, and evidence-linked human review. Each stage must preserve provenance and keep rights decisions separate from factual-quality assessments. Train/validation/test separation must be enforced before deduplication and mixture construction.

For the wider data governance policy, see [Dataset Source Policy](dataset-source-policy.md) and [Training and Evaluation](training-and-evaluation.md).
