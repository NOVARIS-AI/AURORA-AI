# First Trainable Multimodal Pathways

AURORA now has small trainable research encoders for four representative input families:

- Images: convolutional patch projection plus learned patch positions.
- Audio: waveform-window convolution plus learned frame positions and sample-rate-derived timestamps.
- Video: image patches per frame plus learned frame positions and repeated frame timestamps.
- Scientific/sensor time series: per-step feature projection plus learned sequence positions, with units and timestamps retained as metadata.

Each encoder returns `EncodedModality` in the shared hidden dimension. `AuroraModernTransformer.forward_embeddings` routes one encoded sequence through the existing shared Transformer blocks. `forward_multimodal` concatenates multiple encoded streams and processes them jointly through the same blocks.

## Deliberate limits

These are small baseline encoders, not state-of-the-art vision/audio/video models. Image inputs must already be decoded and normalized by the caller. Audio inputs are waveform tensors with an explicit sample rate; no resampling or spectrogram frontend is performed. Video frames are already decoded and sampled; this does not implement a video decoder. Sensor values must be normalized appropriately by a dataset pipeline.

The initial joint path only supports unpadded streams with matching batch size, device and dtype. It preserves timestamp metadata but does not yet inject physical timestamps into attention; sequence positions are currently learned within each encoder and RoPE is applied after concatenation. Therefore temporal synchronization across independently sampled streams is not yet solved. The vocabulary output head is reused as a research projection, not evidence of trained cross-modal generation.

No multimodal training objective, production dataset adapter, trained checkpoint, or capability claim is included. The existing unified training loop remains text-only. Next work must add timestamp-aware attention, padding/missing-modality masks, contrastive and alignment losses, modality-specific decoders, and held-out cross-modal evaluation before any scale-up.
