# Open-data discovery and evidence pipeline

AURORA now has a single bounded command that connects the Hugging Face dataset discovery path to the open-data evidence policy:

```bash
python scripts/run_open_data_pipeline.py \
  --max-datasets 3 \
  --sample-rows 1 \
  --search-term "multilingual educational text" \
  --output-dir data/open-data-pipeline
```

It reads two separate catalogues:

- `configs/training-resource-catalog.json` identifies the discovery provider and research resources.
- `configs/open-data-source-catalog.json` inventories software, datasets and content collections without treating their presence as training permission.

The discovery stage queries public Hugging Face metadata and at most one small viewer sample per selected dataset by default. It does not bulk-download datasets. Samples are staged for inspection and ADIPE/AAIA assessment; the open-data report separately records the card's claimed licence and leaves upstream terms, underlying content rights, privacy and provenance clearance pending unless independent evidence has actually been supplied.

Outputs include the bounded discovery records, sample manifest, ADIPE report, AAIA assessment and `open-data-pipeline-report.json`. The combined report deliberately reports zero training-eligible sources and never starts training or changes weights.

## GitHub Actions

Run **Actions → AURORA Open Data Discovery → Run workflow**. The workflow caps discovery at four datasets and one viewer row per dataset, then uploads reports as a short-lived artifact. It is manual so the repository does not continuously query third-party dataset services without an explicit run.

## Important limits

- A dataset-card licence string is a claim to investigate, not proof that every included work may be used for foundation training.
- An open-source toolkit licence applies to the toolkit, not automatically to the datasets it processes.
- The automated check detects missing evidence and known metadata caveats. It cannot authenticate rights, resolve jurisdiction-specific legal questions, or prove the absence of personal data.
- Unknown or incomplete sources remain blocked. The pipeline does not ask a human workforce to label facts, and it does not pretend model consensus can establish truth.
- This is a discovery and governance pipeline, not a training run. A later training pipeline must consume a separately rights-cleared, version-pinned corpus with leakage-resistant train/validation/test splits.
