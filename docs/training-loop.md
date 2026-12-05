# AURORA training and evaluation loop

`aurora/training_loop.py` now provides an epoch-level loop around caller-supplied approved tensor batches. It includes:

- optimiser updates with finite scalar-loss checks;
- gradient clipping and rejection of non-finite gradients;
- separate train and validation iteration;
- early stopping on validation loss;
- best-validation checkpoint writing through an atomic file replacement;
- SHA-256 of the saved checkpoint and per-epoch loss history.

The loop does not itself read the dataset or prove AAIA approval. The calling experiment must load batches through the verified dataset path, preserve the train/validation/test source split, and retain the intake and split reports. The test split must remain untouched until final evaluation.

The checkpoint contains model and optimiser state dictionaries plus epoch metrics. Load checkpoints only from trusted local experiment outputs and use PyTorch's restricted `weights_only=True` loading mode when restoring.
