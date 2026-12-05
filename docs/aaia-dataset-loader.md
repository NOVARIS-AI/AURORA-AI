# AAIA-bound multimodal dataset reader

`aurora/multimodal_dataset.py` is the next gate after the staging intake. It:

1. requires an intake report whose status is AAIA-approved for every sample;
2. requires the dataset manifest to match exactly the approved sample IDs;
3. verifies the intake receipt's hash, modality and artifact path against the manifest;
4. verifies an explicit train/validation/test assignment for every approved sample;
5. prevents a provenance source from crossing split boundaries;
6. resolves only safe in-root regular files and rejects symlinks;
7. recomputes SHA-256 at read time to detect changes after approval.

Run it after the existing multimodal intake command:

```bash
python scripts/verify_training_dataset.py \
  --manifest data/multimodal/manifest.json \
  --staging-root data/multimodal/staging \
  --intake-report data/multimodal/intake-report.json \
  --aaia-report data/multimodal/aaia-report.json \
  --splits data/multimodal/splits.json \
  --output data/multimodal/dataset-verification.json
```

The split file uses `{"assignments":[{"sample_id":"...","split":"train"}, ...]}`. All three splits must be non-empty, and all samples from one provenance source must remain in one split.

The loader re-verifies the universal AAIA report for every exact content hash and matches the candidate ID against the intake receipt. It returns lazy verified sample handles; bytes are read only when a decoder asks for them, and are hashed again before decoding. It deliberately does not decode untrusted media itself. Dedicated format adapters must transform those bytes into tensors and preserve sample IDs, source IDs, hashes, schema, units and timestamps. No training begins in this stage.
