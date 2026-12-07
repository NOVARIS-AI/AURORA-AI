# Unified multimodal objective scheduling

`aurora.multimodal_training.MultimodalObjectiveScheduler` is the next training-runtime seam for coordinating independently implemented modality objectives against shared model parameters.

Register an objective with a capability family and task name. Each `ObjectiveBatch` carries the typed payload, provenance, and an explicit training approval flag. The scheduler uses deterministic weighted-fair family selection, checks approval, requires finite scalar losses, and returns task-level metrics. `multimodal_optimizer_step` performs one clipped optimizer update over the parameters connected to the selected objective.

Example:

```python
scheduler = MultimodalObjectiveScheduler({"text": 2.0, "images_and_diagrams": 1.0})
scheduler.register("text", "next_token", text_objective)
scheduler.register("images_and_diagrams", "reconstruction", image_objective)
report = multimodal_optimizer_step(scheduler, approved_batches, optimizer)
```

The objective functions are responsible for using AURORA's shared backbone and their appropriate modality-specific prediction/generation heads. This scheduler does not provide those missing heads, a data materializer, cross-modal alignment losses, distributed training, or a complete end-to-end multimodal trainer. Metadata-only media placeholders must be rejected by the modality objective; no payload is inferred from an omitted binary record.

The current model's shared backbone can encode modality embeddings, but its generic vocabulary projection is not a universal decoder. Text, image, audio, video, graph, scientific, biological, geospatial, robotics, music, and 3D output heads must remain task-appropriate and separately validated.
