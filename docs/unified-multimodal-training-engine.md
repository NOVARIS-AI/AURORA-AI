# Unified multimodal training engine

`aurora.unified_multimodal_engine.UnifiedMultimodalTrainingEngine` connects a shared PyTorch model, weighted-fair objective scheduler, task losses and optimizer.

## Execution contract

A caller supplies `prepare_batch(model, raw_batch)`. That callback runs the relevant modality encoder and task head and returns an `ObjectiveBatch` with explicit prediction/target tensors. The engine validates each batch and routes it to its registered family/task objective. The scheduler chooses one eligible family per optimizer update using weighted-fair credits.

## Required per-sample provenance

Every prepared batch must carry `training_approved=True` and provenance fields: `sample_id`, `source_id`, `content_sha256`, `split='train'`, `rights_status='cleared'`, `privacy_status='approved'`, `quality_status='approved'`, `training_status='approved'`, and `safety_status='approved'`. Validation/test records cannot reach optimizer updates. This execution-time gate does not replace the upstream manifest and rights-receipt verifier.

## Controls

- `dry_run()` evaluates the scheduled loss under no-grad and never changes weights.
- `train_step()` performs one clipped optimizer update and reports family/task/loss/gradient metrics.
- `train_prepared()` invokes the modality-aware preparation callback before a scheduled update.
- Checkpoints atomically save model, optimizer, scheduler credits/weights, objective registry and step count.
- Resume requires an exact corpus-manifest SHA-256 match and matching objective registry/configuration.

## Current limitations

This is shared training orchestration, not a complete raw-media dataloader. Modality-specific encoders/task heads must be supplied by the preparation callback. Dataset decoding, source-revision pinning, distributed training, mixed precision, validation/test loops and a full experiment CLI remain separate work. No real training is launched by adding this engine; only deliberately invoked training on independently approved data can update weights.
