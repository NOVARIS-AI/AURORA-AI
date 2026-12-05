# AURORA modality task routing

`aurora/multimodal_tasks.py` now connects decoded tensor batches to task losses:

| Modality family | Training signal |
|---|---|
| Text, code, mathematics, text-like documents, biological text and tool traces | Causal next-byte prediction |
| Images | Masked RGB patch reconstruction; each image must retain visible context |
| Audio, speech and waveform music | Next waveform-chunk prediction |
| Tables, scientific values, sensor series and geospatial numeric features | Next-step numeric prediction |
| Spatial motion, coordinate/action vectors and supported JSON geometry | Next-step coordinate prediction |
| Sampled video | Four-class temporal-order prediction |
| Knowledge graphs | Positive/negative candidate-edge prediction |

Video requires a decoder that supplies sampled frames and an explicit temporal-order label. Graph negative edges are deterministically sampled from absent directed pairs; fully connected graphs or graphs without enough negatives are rejected.

These are starter self-supervised objectives, not the final training recipe. Speech transcription, speaker tasks, music/MIDI structure, document layout, 3D mesh topology, and domain-specific biological objectives still need dedicated heads and datasets. In particular, generic next-byte prediction on biological sequence text is not a substitute for biological modelling.

For images, the vision encoder supports an explicit boolean patch mask and the loss is computed only over masked patches. The mask must be generated reproducibly and retained in experiment metadata.
