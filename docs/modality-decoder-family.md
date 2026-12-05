# AURORA modality decoder family

AURORA now has initial trainable output-head scaffolds in `aurora/modality_decoders.py`:

- byte-token decoder for text, code-like and symbolic sequences;
- RGB patch reconstruction head for image features;
- waveform-chunk head for audio features;
- schema-ordered numeric output head for tables/scientific/time-series features;
- coordinate/action-vector head for spatial features;
- candidate-edge scorer for graph link prediction.

The video path can use the image patch head on temporal frame features, but a full video generator still needs temporal conditioning, audio-video synchronisation, frame codecs and evaluation.

These modules produce tensors, not finished files or useful pretrained content. They do not yet implement MIDI/music generation, speech synthesis, PDF/DOCX creation, 3D mesh decoding, biological-sequence-specific constraints, or safe robot control. The output heads are randomly initialised and require suitable objectives, approved data, and held-out evaluation.

Tests verify tensor shapes, invalid input handling, and gradient flow. They are engineering checks, not capability benchmarks.
