# AURORA training rights-clearance receipt

AURORA's multimodal trainer now requires an exact-sample rights receipt before any
model-weight update. This is separate from the AAIA quality/provenance assessment:
a source can pass technical checks and still be ineligible for training.

## Required file

Place `rights-clearance.json` at
`data/multimodal/rights-clearance.json`. It must have this structure:

```json
{
  "schema_version": 1,
  "purpose": "aurora_model_training",
  "clearances": [
    {
      "sample_id": "exact-manifest-sample-id",
      "source_id": "exact-manifest-source-id",
      "content_sha256": "64-character-sha256-of-exact-sample-bytes",
      "status": "approved_for_model_training",
      "scope": "model_training",
      "permission_basis": "specific licence clause or written permission",
      "rights_holder_or_authority": "identified rights holder or authorised authority",
      "license_or_permission_reference": "stable licence/version or permission record",
      "reviewed_by": "authorised reviewer identity",
      "reviewed_at": "2026-12-06T00:00:00Z",
      "evidence_urls": ["https://official.example/terms-or-permission"]
    }
  ]
}
```

There must be exactly one clearance per sample in the training manifest. The sample
ID, source ID, and SHA-256 must match the exact bytes staged for training. The
declared scope must explicitly include model training. Pending, unknown, retrieval-
only, evaluation-only, mismatched, duplicate, and extra receipts are rejected.

## Important limitation

The code verifies structure, exact sample identity, hashes, and declared scope. It
does **not** authenticate the person submitting the receipt, independently verify
the rights holder, interpret all applicable laws, or certify legal clearance.
The receipt must come from a rights holder or an appropriately authorised source
and link to genuine evidence. A dataset-card licence alone is not sufficient when
it does not cover the underlying works.

The discovery pipeline currently has no cleared training samples. Therefore this
gate intentionally prevents a real knowledge-training run until eligible data and
truthful evidence are supplied. The synthetic training in automated tests only
checks the optimiser and checkpoint code; it is not AURORA knowledge training.

## Run a rights check

```bash
python scripts/check_training_rights.py \
  --manifest data/multimodal/manifest.json \
  --staging-root data/multimodal/staging \
  --intake-report data/multimodal/intake-report.json \
  --aaia-report data/multimodal/aaia-report.json \
  --splits data/multimodal/splits.json \
  --rights-report data/multimodal/rights-clearance.json \
  --output runs/rights-preflight.json
```

The multimodal training workflow also enforces this gate when `launch=true`.
