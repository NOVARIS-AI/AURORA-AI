# AURORA multimodal model architecture

## Scope and honest status

A general-purpose model is not just a text generator. AURORA's long-term design must support language, structured symbols, perception, generation, temporal signals, scientific representations, spatial reasoning, and controlled action. This document is the target architecture, not a claim that these abilities are already implemented.

At this repository version, AURORA has a byte-level text baseline, a shared multimodal Transformer backbone with modality projectors, and randomly initialised encoder scaffolds for images, audio, sampled-frame video, symbolic byte sequences, numeric structured data, spatial features, and graph nodes. These are tensor-level research components—not complete media pipelines, trained capabilities, or a production multimodal model. The modality catalogue and manifest validator provide a governed intake contract.

## Capability families to plan for

| Family | Data types | Eventual model capability |
|---|---|---|
| Language and documents | text, books, permitted document formats, multilingual text | understand, reason over, summarise, translate, generate |
| Structured symbols | source code, markup, mathematics, formulas, proofs | code, debug, execute only in sandbox, solve and explain maths |
| Vision | images, diagrams, charts, scanned pages | image understanding, OCR, visual grounding, image generation |
| Audio and speech | speech, environmental audio, acoustic events | speech recognition, audio understanding, speech generation |
| Music | audio waveforms, MIDI, symbolic notation | music understanding and generation |
| Video | frames, timestamps, audio tracks, clips | temporal understanding, event ordering, video generation |
| Tables and data | CSV, JSON, databases, measurements | analysis, statistics, data transformation |
| Scientific and biological | experimental datasets, units, sequences, structures | domain-specific analysis with provenance and uncertainty |
| Spatial and 3D | geometry, scenes, maps, coordinate frames | spatial reasoning, 3D understanding and generation |
| Time series and sensors | telemetry, sensor readings, event streams | forecasting, anomaly detection, temporal reasoning |
| Action and robotics | action schemas, trajectories, environment observations | simulated planning and bounded action policies |
| Graphs and relations | entities, links, ontologies, knowledge graphs | relational retrieval and structured reasoning |
| Tool interaction | typed tool calls, observations, outcomes | plan, call tools, interpret results, recover from errors |

These are research tracks. Some tasks may use specialised models or deterministic software components connected to AURORA rather than forcing every data type into one neural network immediately.

## Target model architecture

1. **Shared core:** retain a language/reasoning backbone as the initial foundation.
2. **Modality-specific encoders:** dedicated image, audio, video, spatial, scientific, and structured-data encoders convert each input into typed representations. Do not flatten every raw file into UTF-8 bytes.
3. **Alignment/projector layers:** map modality representations into a shared token/latent space, preserving timestamps, spatial coordinates, units, source references, and modality boundaries.
4. **Temporal fusion:** support interleaved sequences such as text + image + audio + video frames, with timestamps and segment identity.
5. **Task-aware output heads:** text, structured code/data, image, audio/speech/music, video, 3D/spatial, and action outputs should have suitable decoders and validity checks.
6. **Tool/action interface:** typed tool schemas, permission checks, sandboxing, action budgets, explicit approval for consequential operations, and observation logging.
7. **Retrieval and memory:** a provenance-preserving external knowledge reservoir; retrieval does not silently modify model weights.
8. **Training orchestration:** separate objectives and data loaders per modality, balanced mixtures, curriculum scheduling, distributed execution, checkpointing, and reproducible experiment manifests.

A single shared model may ultimately combine several of these components, but specialised encoders/decoders and external tools are valid parts of a modern AI system. "Everything" does not mean one giant undifferentiated neural network.

## Training objectives by modality

- **Text/documents:** next-token prediction, span denoising, instruction following, multilingual evaluation.
- **Code:** next-token prediction, repository-level tasks, unit-test feedback, secure sandbox evaluation.
- **Mathematics:** symbolic expression modelling, worked-solution supervision, proof checking and executable verifiers where available.
- **Images:** image-text contrastive/alignment objectives, masked or autoregressive visual modelling, OCR and grounded question answering.
- **Audio/speech:** self-supervised acoustic representation learning, speech transcription, text-audio alignment, speech generation.
- **Music:** audio representation learning, symbolic sequence modelling, conditioned generation and structure evaluation.
- **Video:** frame/clip representation learning, temporal order, audio-video alignment, event localisation and captioning.
- **Tables/science/time series:** schema-aware modelling, forecasting, unit consistency, anomaly detection and reproducible computation.
- **Spatial/3D:** coordinate-aware representation learning, geometry reconstruction, scene understanding and constraint checks.
- **Action/robotics:** offline demonstrations, simulated tasks, reward/outcome verification, safety constraints and human-supervised deployment boundaries.
- **Tool traces:** learn from action-observation-result sequences, including labelled errors and recovery, not merely raw logs.

No objective should be activated until its dataset, rights, labels, verifier, and evaluation split are ready.

## Universal intake and AAIA

Every modality sample must carry a stable sample ID, source ID, artifact reference, media type, exact SHA-256 of the bytes, and modality-specific metadata. The validator checks structural completeness only.

Every sample must then pass the existing universal AAIA gate using kind `traditional_training_data` and the exact file hash. The receipt also requires source/version, provenance, permission basis, privacy, safety, quality, human review, and an independent evaluation plan. AAIA approval means eligible for a separately controlled pipeline; it is not automatic training.

For tool traces and software capabilities, continue using the dedicated software/tool-trace requirements, including test evidence and least-privilege review. Never train directly from unreviewed tool logs.

## Implementation sequence

1. **Text baseline:** complete controlled text pretraining and evaluation first.
2. **Structured data and code:** add schema-aware loaders, code task fixtures, sandboxed verifiers, and separate evaluation.
3. **Images and documents:** add safe file decoding, OCR/document parsing, image encoders, alignment and visual benchmarks.
4. **Audio and speech:** add resampling/segmentation, audio encoders, transcription and speech-output evaluation.
5. **Video:** build timestamped frame/audio extraction and temporal modelling after image and audio pipelines work.
6. **Mathematics/science/time series:** add structured representations, units, deterministic calculators/verifiers and domain-specific held-out tasks.
7. **Spatial/3D/action:** add geometry/coordinate-aware data, simulation-first action learning, and safety validation.
8. **Unified multimodal training:** train alignment and cross-modal tasks, then evaluate each modality and cross-modal transfer.
9. **Distributed scale:** use multi-GPU/multi-node training only when the data, architecture, budget and hardware are ready.

Do not jump to stage 8 before the earlier data and evaluation foundations exist. A modality is "implemented" only when its loader/encoder or decoder, training objective, evaluation suite, and documented data governance all exist.

## Current implementation in this commit

- `aurora/modalities.py`: catalogue of modality families, structural sample validation, duplicate-ID detection, and exact-hash AAIA receipt enforcement.
- `aurora/multimodal_model.py`: shared Transformer backbone, trainable per-modality projectors, modality identity embeddings, mixed-sequence fusion, padding/causal masks, and a text-token output head. It accepts pre-encoded feature tensors; it does not yet contain the image/audio/video/spatial encoders themselves.
- `aurora/vision.py`: first trainable ViT-style image patch encoder with a class token, learned/interpolated 2D positions, and a feature sequence that connects to the shared image projector. It is randomly initialised and still needs approved data, a learning objective, and held-out visual evaluation.
- `aurora/modality_encoders.py`: initial trainable encoder paths for waveform audio, sampled-frame video, symbolic byte sequences, numeric structured data, spatial/action features, and graph node sequences. These are research scaffolds and require modality-specific preprocessing, objectives, data and evaluation before useful capability can be claimed.
- `tests/test_modalities.py`: catalogue, validation, and gate tests.
- `configs/multimodal-manifest.example.json`: example staged image sample, explicitly not approved.
- The shared multimodal backbone and initial encoder family cover image, audio, sampled-frame video, symbolic, structured, spatial, and graph feature paths. `aurora/multimodal_objectives.py` now provides tested loss primitives for next-token prediction, paired contrastive alignment, masked feature reconstruction, temporal order, and graph link prediction. These objective functions are not yet connected to a complete dataset-to-model training loop. Initial output heads now exist in `aurora/modality_decoders.py` for byte tokens, image patches, audio chunks, structured values, spatial vectors, and graph edges. They are tensor-level reconstruction/generation scaffolds, not finished modality decoders. Robust file parsers, MIDI/music and speech-specific heads, video/audio synchronisation, 3D mesh decoding, biological-sequence constraints, an AAIA-bound multimodal batch loader, approved multimodal datasets, and independent multimodal evaluation sets are still absent. `aurora/multimodal_trainer.py` provides finite-loss, clipped optimiser steps for individual and weighted registered objectives, but it still consumes caller-produced tensors. It is not yet connected to a governed multimodal dataset loader or epoch-level experiment runner. No multimodal training run has started.


## Objective implementation milestone

See [Multimodal Learning Objectives](multimodal-learning-objectives.md) for the current tested objective functions, their supervision assumptions, and missing integrations. The objective library is a set of loss functions; it does not load data, verify licences, construct model predictions, or start optimisation by itself.


## Decoder implementation milestone

See [Modality Decoder Family](modality-decoder-family.md) for the initial trainable output heads, their tensor contracts, and the capabilities that remain unimplemented. These heads require training and file-format adapters before they can generate usable media.


## Optimisation engine milestone

See [Multimodal Training Engine](multimodal-training-engine.md). The optimiser-step layer is implemented and tested; AAIA-bound batch construction, task scheduling, checkpoint evaluation, and an end-to-end training command remain outstanding.
