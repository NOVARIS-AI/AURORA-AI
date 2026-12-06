# Open-data discovery and rights preflight

AURORA can now run a bounded public dataset discovery pass and automatically join
its dataset-card metadata to the fail-closed open-data evidence policy.

## Run locally

```bash
python scripts/run_dataset_discovery.py \
  --catalog configs/training-resource-catalog.json \
  --output-dir data/dataset-discovery \
  --max-datasets 4 \
  --sample-rows 2

python scripts/build_discovery_rights_report.py \
  --discovery data/dataset-discovery/dataset-discovery.json \
  --output data/dataset-discovery/open-data-eligibility.json
```

The discovery pass reads a small number of public dataset cards and viewer rows.
It does not download full corpora. It preserves source IDs, dataset revisions,
row locations and SHA-256 hashes, routes staged samples through ADIPE and AAIA,
and keeps claims unverified. Pattern-based privacy checks are only a first-pass
filter and cannot prove that data contains no personal information.

## Supply additional evidence

An optional JSON file may contain evidence records keyed by exact Hugging Face
dataset ID. Only these fields are accepted:

- `license`, `license_url`
- `intended_use`
- `upstream_terms_status`
- `content_rights_status`
- `privacy_status`
- `provenance_status`

Pass it with `--evidence path/to/evidence.json`. Dataset identity, URL and
revision are always taken from the discovery report, not overridden by this
file. The values are assertions to be checked against primary documentation;
the script cannot independently authenticate them.

A dataset-card licence is recorded as a claim, not as proof. Missing evidence
fails closed. Even a mechanically complete record returns
`evidence_complete_external_rights_review_still_required`; the report never
grants training eligibility or legal clearance.

## GitHub Actions

Run **AURORA Open Data Discovery and Rights Preflight** from the Actions tab.
The workflow uses bounded limits and uploads metadata reports only; it excludes
the raw staged sample-text directory. No API keys or paid services are needed.

## Training boundary

This workflow is discovery and evidence preflight only. It does not create a
training mixture, change model weights, approve data for training, or launch
the multimodal trainer. AURORA's current rights checks do not independently
verify copyright, upstream contracts, privacy, publisher identity or legal
permission. Keep unresolved records out of training.
