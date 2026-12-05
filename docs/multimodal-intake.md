# Multimodal staging intake

This is the first executable intake adapter after the modality catalogue. It validates local staged files, checks their exact SHA-256 against the manifest, performs limited structural checks for UTF-8 text, JSON, and CSV, and requires the universal AAIA receipt for the exact bytes.

## Run

```bash
python scripts/prepare_multimodal_batch.py \
  --manifest configs/multimodal-manifest.json \
  --staging-root data/multimodal-staging \
  --aaia-report data/aaia/multimodal-approved.json \
  --output experiments/multimodal-intake-report.json
```

The manifest's `artifact_ref` must be a relative path beneath the staging root. Symlinks, path traversal, empty files, oversized files, mismatched hashes, malformed JSON/CSV, and missing AAIA receipts are blocked.

## Scope

- Text/code/math/sequence samples receive strict UTF-8 and non-empty checks.
- JSON containers receive JSON parsing only; code is never executed.
- CSV receives header and consistent-column-count checks.
- Binary image/audio/video/3D data receives byte/hash and metadata checks only. This stage does not decode media or prove that metadata matches the underlying file.
- Every accepted sample must match exactly one approved AAIA `traditional_training_data` receipt.
- The report says `aaia_approved_staged_for_modality_adapter`, not trained or model-supported.

The next engineering stage is dedicated, resource-limited decoders and validators for images, audio, video, and spatial formats, followed by modality encoders/decoders and held-out benchmarks. No data is automatically crawled, licensed, approved, or trained by this command.
