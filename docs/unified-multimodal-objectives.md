# Unified multimodal task objectives

AURORA routes supervision by task shape rather than forcing every modality into one loss. The shared backbone receives modality-specific encodings; task heads emit predictions with explicit tensor contracts.

## Implemented objective families

- Text, code, documents and symbolic music: next-token cross entropy.
- Biological sequences: categorical alphabet-token cross entropy with optional ignore index and validity mask.
- Images, audio, structured tables and time series: masked or unmasked feature reconstruction.
- Video: temporal-order classification.
- Graphs: sampled positive/negative edge binary cross entropy plus node-feature reconstruction.
- 3D point clouds: symmetric squared Chamfer distance over bounded point sets.
- Paired cross-modal representations: symmetric in-batch contrastive alignment (InfoNCE).
- Latent prediction: stop-gradient representation prediction primitive.

## Training gate

These functions compute differentiable losses; they do not approve source data. The existing objective scheduler still requires each batch to carry an explicit training approval flag and a registered task objective. The training entrypoint must additionally validate exact content hashes, source-isolated splits, rights/privacy/quality/safety receipts and the corpus manifest before any optimizer update.

The second corpus slice is a staging artifact only. Its records remain unapproved and no optimizer was run by corpus collection. Randomly initialized output heads and a finite loss on synthetic test tensors do not demonstrate learned modality competence.

## Tensor contracts

- Biological logits: [B,S,V]; target token IDs: [B,S]. Padding can use ignore_index (default -100).
- Point clouds: predicted and target XYZ tensors [B,N,3], with no more than 2048 points per set by default. Chamfer distance is symmetric and differentiable through pairwise distances.
- Graph node predictions must match the source node-feature shape; edge logits are trained only against explicitly sampled candidate edges.
- Cross-modal contrastive batches must contain at least two correctly paired examples in a common projected feature space.

Losses should be combined only when their target semantics and data provenance are valid. Do not use metadata-only media references as tensor supervision.
