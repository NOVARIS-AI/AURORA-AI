# Unified multi-objective task training

`aurora/multi_objective_training.py` connects the objective mixer to actual trainable task modules. Each task module owns its input interpretation, modality-specific forward path, and loss calculation. The coordinator executes the task modules present in a batch, combines their losses with `ObjectiveMixer`, and updates all participating modules through one optimizer.

## Task-head contract

A registered `nn.Module` receives its task payload and returns either a scalar loss tensor or a mapping with a scalar `loss` and optional scalar tensor metrics. Task names must match objective names configured in the mixer. Batches may be sparse: a batch can contain text and image tasks while another contains audio, sensor, or other tasks. Only modules used by that batch contribute gradients.

## Training

`run_multi_objective_epoch` supports training and evaluation, gradient accumulation, clipping, per-task loss reporting, and sparse batches. `train_multi_objective` adds epoch-level validation and atomic checkpoints containing model, optimizer, and run history.

## Integration boundary

This is the shared execution layer, not an implementation of missing modality encoders, tokenizers, decoders, diffusion/flow generators, datasets, or a complete foundation model. Existing and future pathways plug in by implementing the task-head contract. Dataset pairing, synchronization, provenance, rights, split isolation, and task-specific benchmarks remain required. No training run is started by adding this code.
