# Built-in modality adapter bridge

AURORA now has a registry-ready bridge for the existing image, audio, video,
sensor/time-series, geospatial, graph, 3D point-cloud and biological-sequence
encoders. The adapters return the common `EncodedModality` contract and retain
relevant timestamps, units, coordinate reference metadata, graph schema
metadata and biological tokenizer identifiers.

## Contract and boundaries

- Payloads must already be decoded, validated tensor mappings. These adapters
  do not fetch URLs, decode arbitrary files, or bypass the media materializer.
- Dimensions such as sensor feature count, graph node feature count and
  biological vocabulary size are explicit configuration inputs.
- Biological tokenization is caller-owned; the adapter only embeds token IDs.
- Geospatial values retain caller-provided units and CRS metadata; no
  coordinate transformation or geodetic correctness is implied.
- Encoders are research baselines. Registration is not evidence of model
  capability, dataset approval, or training readiness.
- Training remains disabled pending rights/privacy/quality approval, safe
  materialization, modality-specific evaluations and a validated shared-core
  training recipe.

Use `register_builtin_adapters` to populate a `ModalityAdapterRegistry`.
