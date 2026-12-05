# AURORA modality byte-to-tensor adapters

`aurora/modality_adapters.py` provides an explicit decoder registry. Decoders receive a `VerifiedSample` from the exact-hash AAIA dataset reader and return tensors; no pickle, shell command, arbitrary Python, or notebook execution is permitted.

## Built-in formats

- UTF-8 symbolic content: plain text, Markdown, source text, LaTeX, Turtle, NDJSON and JSON byte sequences;
- PDF and DOCX text extraction through the optional `documents` extra;
- JPEG, PNG and WebP RGB decoding through the optional `vision` extra;
- sampled RGB video frames through the optional `video` extra (PyAV and Pillow);
- numeric CSV and JSON matrices for tables, scientific data, sensor series and geospatial features;
- JSON coordinate/action matrices with explicit integer kind IDs;
- JSON graph node-feature matrices and candidate edge pairs;
- uncompressed PCM WAV with 1 or 2 channels and 8/16/32-bit samples, resampled to 16 kHz;
- FLAC, Ogg and MP3 where the optional `audio` extra and local libsndfile build support the container.

The numeric adapters expect explicit matrices. Units, coordinate frames, timestamp semantics, column meanings and domain schemas must be reviewed and retained; converting values to floats does not make them scientifically comparable.

## Deliberately unsupported by default

MIDI, glTF/OBJ mesh topology, and speech transcription still need dedicated parsers, heads and objectives. Optional parsers must be installed explicitly; the base environment stays lightweight. Video samples require at least four decoded frames for temporal-order training.

A decoder returning tensors is not itself a training approval. Samples still need exact-hash AAIA approval and source-isolated train/validation/test splits.


## Optional decoder installation

- Images: `pip install -e ".[vision]"`
- Video: `pip install -e ".[video]"`
- PDF/DOCX: `pip install -e ".[documents]"`
- FLAC/Ogg/MP3: `pip install -e ".[audio]"`

The combined environment can install `pip install -e ".[vision,video,documents,audio]"`. These optional libraries increase storage and installation cost; install only the formats present in the reviewed corpus.
