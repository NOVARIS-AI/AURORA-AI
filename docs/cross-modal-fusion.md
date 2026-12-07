# Cross-modal fusion and alignment

AURORA now has a timestamp-aware fusion module that consumes validated
`EncodedModality` sequences in a common hidden dimension. It adds learned
modality identity embeddings, continuous relative-time features when timestamps
exist, and runs a bidirectional Transformer over the concatenated segments.
Padding masks are preserved and pooled representations use masked means.

The symmetric InfoNCE alignment objective accepts paired batch embeddings;
matching batch indices are treated as positive pairs. Dataset pairing must be
provided by a trusted upstream sampler—this module does not guess pair identity.

## Important boundaries

- This is a research architecture component, not a trained capability.
- Inputs must already be encoded, validated and rights-cleared.
- Timestamp units are seconds; no automatic clock synchronization or
  cross-source timestamp correction is attempted.
- Missing timestamps receive no time embedding.
- The module does not currently provide learned resampling, fine-grained
  token/frame alignment, modality dropout, missing-modality augmentation,
  retrieval calibration or task-specific decoders.
- Fusion is bidirectional and is not a causal language-model decoder. Use the
  appropriate task architecture for autoregressive generation.
- Training remains disabled until paired-data quality, leakage-resistant
  evaluation, modality-specific metrics and shared-backbone integration are
  independently validated.
