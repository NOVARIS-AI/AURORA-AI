# AURORA modality byte-to-tensor adapters

`aurora/modality_adapters.py` provides an explicit decoder registry. Decoders receive a `VerifiedSample` from the exact-hash AAIA dataset reader and return tensors; no pickle, shell command, arbitrary Python, or notebook execution is permitted.

## Built-in formats

- UTF-8 symbolic content: plain text, Markdown, source text, LaTeX, Turtle, NDJSON and JSON byte sequences;
- numeric CSV and JSON matrices for tables, scientific data, sensor series and geospatial features;
- JSON coordinate/action matrices with explicit integer kind IDs;
- JSON graph node-feature matrices and candidate edge pairs;
- uncompressed PCM WAV with 1 or 2 channels and 8/16/32-bit samples.

The numeric adapters expect explicit matrices. Units, coordinate frames, timestamp semantics, column meanings and domain schemas must be reviewed and retained; converting values to floats does not make them scientifically comparable.

## Deliberately unsupported by default

PDF/DOCX parsing, raster image decoding, FLAC/MP3/Ogg audio, compressed video containers, MIDI, glTF/OBJ mesh decoding, and speech transcription need dedicated format adapters and tests. The model has early encoder pathways for many of these modalities, but the repository does not pretend the raw files can already be decoded. Add a reviewed decoder to `ModalityDecoderRegistry` before those samples can be used.

A decoder returning tensors is not itself a training approval. Samples still need exact-hash AAIA approval and source-isolated train/validation/test splits.
