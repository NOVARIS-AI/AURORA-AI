# AURORA Multimodal Interface Contract

This is the first executable data-interface layer for AURORA's open-world multimodal research. It does not modify the text trainer or claim that any modality is trained.

## Manifest format

A manifest is JSON with `schema_version: 1`, `manifest_type: aurora_multimodal_training`, and a non-empty `samples` array. Each sample has a unique `sample_id`, `source_id`, a source-isolated `split` (`train`, `validation`, or `test`), and one or more typed `segments`.

Each segment carries an open-world `modality` identifier, media type, encoding, relative payload path, SHA-256, byte length, and optional timing, units, coordinate frame, schema and alignment metadata. New modality identifiers do not require changing a hard-coded enum.

Every segment must independently pass the training governance gate: rights cleared for the specific use, privacy public-non-personal or consented, safety approved, training eligibility approved, and a permission receipt identifier present. A receipt ID is a traceability field, not proof that the issuer is authentic or that the legal assessment is correct.

## Validation

```bash
python scripts/validate_multimodal_manifest.py --manifest data/multimodal/manifest.json --payload-root data/multimodal/payloads
```

Use `--metadata-only` only for preliminary manifest inspection. Normal validation verifies that every payload exists under the declared root, matches its byte length and SHA-256, and does not escape the root through path traversal.

The report explicitly sets `semantic_alignment_verified` and `rights_legally_certified` to false. This validator checks structure, governance labels and file integrity; it does not decode images/audio/video, inspect scientific units, prove pairings, validate semantic alignment, authenticate receipts or provide legal advice.

## Deliberate boundary

The current `aurora/unified_training.py` remains text-only. This contract is a safe ingestion boundary and does not silently route multimodal data into the text-only model. Modality decoders, modality-specific validation, paired-stream alignment checks, encoders/decoders and multimodal training objectives require subsequent implementations and evaluations.
