# Universal Multimodal Capability Contract

The machine-readable source of truth is `configs/training-constitution.json`, under `scope.multimodal_policy.capability_contract` and `scope.multimodal_policy.modality_capability_matrix`.

## Non-negotiable target

Every registered modality family is in scope for both:
- **Understanding:** ingest, encode, interpret, reason about, and ground the modality.
- **Generation/output:** synthesize, reconstruct, predict, simulate, transform, or serialize meaningful outputs in that modality.

This applies to all current families and future additions. The taxonomy is open-world: the matrix is a versioned planning and audit scaffold, not a closed list.

## One foundation, specialized pathways

AURORA targets a shared foundation with modality-aware encoders/tokenizers and modality-aware decoders/generators. Specialized pathways may be necessary because waveforms, images, molecular structures, code, 3D geometry and action sequences have different mathematical and validity constraints. They must nevertheless connect through shared representations and support cross-modal conditioning where meaningful.

A modality may have multiple output heads or generative mechanisms. For example, video may require a temporal latent generator plus frame decoder and synchronized audio pathway; scientific data may require typed array decoders and simulators; code requires syntax-aware generation and executable tests.

## Required lifecycle for every modality

1. Ingest and validate source payloads, metadata, units, timestamps, coordinate frames and permissions.
2. Encode or tokenize into a modality-aware representation.
3. Understand and reason over the representation, alone and jointly with other modalities.
4. Generate, predict, reconstruct, simulate or transform a meaningful output.
5. Decode or serialize the output into a valid modality-native form.
6. Validate output-specific constraints and provenance.
7. Evaluate end-to-end understanding and generation on held-out data.

## Open-world registration

A new modality must declare its input forms, understanding tasks, generation/output tasks, transformations, output validators, evaluation metrics and governance requirements. Registration must not require adding a fixed enum or redesigning the shared foundation.

## Evaluation and honest status

A schema, adapter, downloaded checkpoint or metadata reference is not evidence of model capability. A modality is considered supported only after its pathway is trained, decoded end-to-end and evaluated reproducibly on held-out data. Report understanding and generation separately for every modality, plus cross-modal tasks and missing/noisy-modality robustness.

Generation is modality-appropriate; it does not require arbitrary synthesis where that is not meaningful. It includes structured outputs, forecasts, reconstructions, simulations and action representations where those are the correct output form.

## Governance

Every pathway remains subject to rights, privacy, consent, safety and provenance gates. Domain-specific constraints such as physical units, coordinate frames, temporal synchronization, biological validity, code execution safety and hardware limits must be checked. Simulated outputs must remain distinguishable from observed evidence.

## Current implementation boundary

The repository now includes an open-world output-generator registry, typed generation requests/results, optional modality-specific output validators, a text next-token prediction head that can reuse the modern Transformer's output projection, and a route from fused shared hidden states into a selected generator. This is architecture scaffolding, not trained generation capability. The text pathway predicts one next token only; it is not an autoregressive decoder. Native image/audio/video and other modality decoders, modality-specific training objectives, multimodal training loops, timestamp-aware fusion, and held-out evaluation remain to be implemented. Existing encoders and generators are research baselines until trained and evaluated end to end.
