# Shared multimodal batch pipeline

The new aurora.multimodal_batch_pipeline module connects the tensor-level modality model to the provenance-gated unified optimizer engine.

## Data path

1. The corpus and materialization pipeline stage source metadata and materialize only assets that pass its independent rights, privacy, quality and training gates.
2. A modality-specific decoder/normalizer produces finite PyTorch tensors with explicit shapes, units, timestamps and schema metadata.
3. The caller supplies modality, inputs, targets, provenance and an explicit training_approved flag.
4. prepare_shared_model_objective_batch invokes AuroraMultimodalSystem.forward. Its modality encoder, shared Transformer backbone and task head produce predictions.
5. The resulting ObjectiveBatch is passed to UnifiedMultimodalTrainingEngine, which independently rechecks the train split and every approval before an optimizer step.

## Wired objective families

| Modality | Objective |
|---|---|
| Text, code, documents, mathematics, tool traces | Next-token cross entropy |
| Biological sequences | Categorical sequence cross entropy |
| Images, audio, speech, music, tables, scientific/sensor, geospatial | Tensor reconstruction |
| Video | Temporal-order classification |
| Graphs and networks | Node reconstruction plus optional adjacency BCE |
| 3D geometry | Bounded symmetric Chamfer distance |

## Safety and limitations

- This module does not fetch URLs, decode arbitrary files, deserialize pickle, infer licensing, or grant approvals.
- Approval flags and provenance are carried through unchanged; the training engine independently rejects missing or pending statuses.
- Inputs must already be decoded/normalized tensors accepted by the configured AuroraMultimodalSystem. Configured feature dimensions must match the source schema.
- These task heads are research pathways. Tensor-shape compatibility is not evidence of learned capability.
- Cross-modal paired alignment remains a separate objective path and is not fabricated from unrelated single-modality samples.
- No training run is started by importing or preparing a batch.
