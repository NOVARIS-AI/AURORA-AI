# AURORA modality encoder family prototype

This milestone adds small trainable encoder building blocks across the modality families in the catalogue.

| Modality family | Encoder path | What it accepts |
|---|---|---|
| Images | `AuroraVisionEncoder` in `aurora/vision.py` | RGB image tensors, patchified into visual tokens |
| Video | `AuroraVideoEncoder` | sampled RGB frames, per-frame vision features plus temporal Transformer |
| Audio and speech | `AuroraAudioEncoder` | mono/stereo waveform tensors, convolutional time tokens |
| Music | audio encoder starting point | waveform tokens; symbolic MIDI decoding/encoding is not yet implemented |
| Code, mathematics, text-like documents and traces | `AuroraSymbolicEncoder` | byte-token sequences; PDF/DOC parsing and code execution are not included |
| Tables, scientific data, sensor time series and geospatial features | `AuroraStructuredEncoder` | numeric feature sequences with externally supplied schema/unit encoding |
| Spatial motion, 3D and action features | `AuroraSpatialEncoder` | coordinate/action feature sequences with type IDs |
| Knowledge graphs | `AuroraGraphEncoder` | node feature sequences and optional adjacency blocking mask |
| Biological sequences | symbolic encoder starting point | byte-token sequences; biological-specific tokenisation/objectives remain future work |

## Shared-backbone connection

Each encoder emits `[batch, sequence, feature_dim]` features. Configure a matching projector in `AuroraMultimodalBackbone`, then call `embed_modality` and combine the returned tokens with text or other modality segments before `forward_embeds`.

## Critical limitations

These components are randomly initialised research scaffolds. They do not establish competent image recognition, speech recognition, transcription, music understanding, video comprehension, code execution, mathematical reasoning, graph reasoning, robotics control, or scientific prediction. File decoding, robust preprocessing, modality-specific objectives/decoders, dataset rights review, and held-out evaluations are still required. The audio path is a learned waveform frontend, not a spectrogram foundation model or speech recogniser. The graph encoder is a small attention encoder, not a full graph neural network with typed edge messages.

No training is launched by this change. Training must wait for AAIA-approved data, separate validation and held-out test sets, objectives, and a reproducible multimodal training adapter.
