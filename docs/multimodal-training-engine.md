# AURORA multimodal optimisation engine

`aurora/multimodal_trainer.py` provides a controlled optimiser-step layer for the registered objectives. It supports:
- individual objective updates through the objective registry;
- one weighted update combining multiple precomputed task losses;
- finite scalar-loss checks;
- gradient clipping and non-finite gradient rejection;
- per-step objective, loss, gradient norm and task-loss reporting.

The caller supplies the optimiser and trainable parameters. Predictions must already be connected to the intended encoders/backbone/heads by PyTorch autograd.

## What this does not do

This is not yet a complete training program. It does not load multimodal batches, bind sample tensors to AAIA receipts, decode media, create train/validation/test splits, schedule tasks, evaluate checkpoints, or run epochs. It must only be called with batches that have already passed the AAIA-bound intake and split-integrity checks.

The next engineering milestone is a dataset-to-batch adapter that verifies each sample's exact bytes and AAIA receipt, then routes supported sample types through the matching encoder, shared backbone, output head and objective. Only after that and a genuinely approved dataset plus independent held-out set exist should AURORA begin a real multimodal training run.
