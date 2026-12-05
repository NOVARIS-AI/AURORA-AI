# AURORA integrated multimodal system

`aurora/multimodal_system.py` composes the initial modality encoders, shared multimodal Transformer, and output heads into one PyTorch module.

## Connected pathways

- text, code, mathematics, document-like byte sequences, biological sequence text, and tool traces -> symbolic byte encoder -> shared core -> byte-token logits;
- images -> vision patch encoder -> shared core -> RGB patch reconstruction;
- audio, speech and music waveform tensors -> audio encoder -> shared core -> waveform-chunk reconstruction;
- sampled video frames -> vision plus temporal encoder -> shared core -> four-class temporal-order prediction;
- tables, scientific numeric data, sensor series and geospatial numeric features -> schema-configured structured encoder -> shared core -> numeric reconstruction;
- 3D/spatial/action feature vectors -> typed spatial encoder -> shared core -> numeric reconstruction;
- graph node features -> graph encoder -> shared core -> candidate-edge scores.

The model accepts already-decoded tensors. It does not yet parse PDF/DOCX, decode arbitrary image/audio/video containers, transcribe speech, generate MIDI, create 3D meshes, or safely execute robotics actions. Those require explicit, reviewed format adapters and modality-specific objectives.

## Input contracts

Callers must provide tensors using the keys shown by each encoder's forward signature. Structured and spatial feature dimensions must be configured at construction time; units, coordinate frames, column schemas, sampling rates and timestamps must be normalised and retained as provenance by the caller.

## Status

This connects the model components in one differentiable architecture and has synthetic integration tests for tensor shapes and gradient flow. It is not pretrained. Synthetic tests are not a corpus and do not justify training. The AAIA-bound dataset/split pipeline and independent evaluation harness are still required before real training.
