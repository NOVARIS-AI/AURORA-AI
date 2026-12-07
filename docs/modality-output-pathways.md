# Open-World Modality Output Pathways

AURORA now has an explicit output-side architecture seam that mirrors its input adapter registry.

## Contract

A `GenerationRequest` identifies a target modality and supplies shared hidden states, interpretation metadata and output constraints. A modality-specific `ModalityGenerator` returns a `GeneratedModality` containing a native or typed payload. A registry routes requests by open-world modality identifier and can run a modality-specific output validator.

Generators may implement synthesis, reconstruction, prediction, simulation, transformation or serialization. A modality is not considered supported merely because a generator class is registered. Real support requires a trained pathway, native decoding, domain validation and reproducible held-out evaluation.

## First connected output head

`TextNextTokenGenerator` can reuse the modern Transformer's existing output projection. It predicts one next token from the final shared hidden state. This is deliberately a narrow training/architecture baseline: it does not implement autoregressive decoding, tokenizer decoding, or trained text generation.

The modern Transformer exposes `encode_embeddings` and `encode_multimodal` so output heads can consume shared hidden states instead of being forced through the text vocabulary head.

## Extension pattern

Register a new modality-specific generator and, where appropriate, an output validator. No global modality enum is required. Distinct domains should retain specialized decoders and validity checks (for example, image codecs, audio synthesis, molecular geometry, physical units, coordinate frames, temporal synchronization and executable-code tests).

## Current boundary

This change adds a reusable output contract, registry, validators, and a first text next-token prediction head. It does not add image/audio/video or other native decoders, a full autoregressive decoder, multimodal generation losses, trained weights, or a multimodal training loop. The model remains an untrained research architecture until training and evaluation demonstrate otherwise.
