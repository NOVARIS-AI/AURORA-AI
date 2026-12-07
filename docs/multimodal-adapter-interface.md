# AURORA Modality Adapter Interface

`aurora.multimodal_adapters` defines the typed seam between modality-specific encoders and a future shared representation backbone.

- `ModalityInput` carries an open-world modality identifier, payload and metadata.
- A `ModalityAdapter` implements `encode(item, hidden_size=...)`.
- `EncodedModality` carries floating-point embeddings shaped `[batch, sequence, hidden]`, a matching binary attention mask, optional timestamps, and segment metadata.
- `ModalityAdapterRegistry` explicitly registers and invokes adapters without a hard-coded modality enum.

Adapters must project to the requested shared hidden size while preserving relevant structure in metadata: timestamps and chunk boundaries for temporal media; units and coordinate frames for spatial/scientific signals; channel and sample-rate information for audio; schema/version information for structured data.

## Current boundary

No production image, audio, video, depth, tactile, action, scientific or other modality adapter is registered. Tests use a synthetic hyperspectral adapter only to verify the interface. This interface is not yet connected to `AuroraModernTransformer` or `unified_training.py`; the current trainer remains text-only. A future backbone integration must define typed positional/temporal handling, modality-aware attention or routing, batching, loss masks and checkpoint compatibility, then demonstrate held-out cross-modal gains.
