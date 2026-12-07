# Verified multimodal batching

`aurora.multimodal_batching` adds the first explicit batching layer between
hash-verified artifact decoding and model-forward preparation.

- Groups by exact modality and split; train, validation and test never mix.
- Preserves sample IDs, source IDs, content hashes and per-sample metadata.
- Pads only declared sequence/time axes and emits boolean validity masks.
- Requires exact shape compatibility for all other tensor dimensions.
- Does not infer rights, privacy, quality, safety or training approval.
- Does not construct optimizer-ready `ObjectiveBatch` records or start training.

The next integration step is a task-specific target builder that consumes these
batches, supplies explicit supervision targets, carries each sample's approval
receipt, and maps model outputs to the registered objective. The current
training engine's single-provenance gate must be extended carefully before
multi-sample optimizer batches are enabled; approval must be checked for every
member, never inferred from the batch as a whole.

This is batching infrastructure, not evidence that every one of the 21 lanes
already has a complete codec, model head or trained capability.
