# AURORA task-objective implementation

The `aurora.task_objectives` module provides differentiable, task-shaped losses and a registration helper for `MultimodalObjectiveScheduler`.

## Implemented losses

- Text/code/documents/symbolic token streams: causal next-token cross entropy with validity masks and padding ignore.
- Biological sequences: categorical alphabet cross entropy with ignore-index and validity masks.
- Image/audio/speech/music/structured/sensor/geospatial tensors: exact-shape masked MSE or L1 reconstruction.
- Video: temporal-order classification from explicit order labels.
- Graphs: node-feature MSE plus optional BCE-with-logits on explicitly supplied candidate edges.
- 3D geometry: symmetric squared Chamfer distance for bounded XYZ point sets, chunked to limit pairwise-distance memory.
- Paired modalities: symmetric InfoNCE via the existing cross-modal alignment primitive.
- Latent prediction: MSE with stop-gradient target branch.

`register_default_objectives(scheduler)` binds these losses to explicit family/task keys. Payloads are mappings of tensors and task metadata; no silent modality fallback exists.

## Safety and training boundary

Registration is not data approval. `ObjectiveBatch.training_approved` remains mandatory, and the upstream corpus manifest/rights/privacy/quality/safety receipt gate must still validate before setting it. Metadata-only media placeholders are rejected. These losses and their synthetic unit tests do not launch training or demonstrate learned capability.

## Key tensor contracts

- Next-token and biological logits: `[B,S,V]`; token IDs: `[B,S]`.
- Reconstruction: prediction and target must have exactly equal shapes.
- Video order: logits `[B,C]`, labels `[B]`.
- Graph nodes: prediction and target exact same shape; edge logits/targets exact same shape.
- Point clouds: `[B,N,3]`, at most 2048 points per set by default.
- Contrastive pairs: matching `[B,D]`, at least two correctly aligned pairs.
