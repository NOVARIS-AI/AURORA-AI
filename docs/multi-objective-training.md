# Multi-objective training constitution

AURORA now has a composable objective mixer in `aurora/objective_mixer.py`. It combines scalar losses emitted by actual task heads and training lanes. The initial supported objective vocabulary is intentionally open: autoregressive token prediction, masked/latent prediction, paired modality alignment, feature reconstruction, temporal ordering, graph/link prediction, and future task-specific objectives can be configured by name.

## Weighting

Each objective receives a non-negative base weight. Optional epoch warmup ramps an objective linearly from zero to its base weight. Active weights are normalized by default so adding a task does not automatically multiply the total gradient scale. Sparse batches may omit objectives that do not apply; unknown objective names, non-finite losses, non-scalar losses, and batches with no active objective are rejected.

## How it fits together

The modality encoders produce representations; task heads produce task-specific predictions; existing objective functions calculate the corresponding losses; the mixer combines the losses; the shared optimizer updates the participating model components. This separates modality architecture from learning objective and permits multiple objectives to train together without pretending every output head already exists.

## Important boundary

The mixer does not create missing text/audio/image/video/3D generation heads, tokenize every modality, synchronize datasets, or start training. It is a shared optimization primitive. Dataset rights, task-head implementations, modality-specific decoders, benchmark design, and compute remain explicit requirements.
