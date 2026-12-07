# AURORA multimodal learning objectives

AURORA now has a small, tested objective library in `aurora/multimodal_objectives.py`. It defines reusable loss functions; it does **not** imply that the relevant data, prediction heads, or end-to-end pipelines already exist.

## Implemented objective primitives

| Objective | Intended learning signal | Current function |
|---|---|---|
| Causal byte-token prediction | Predict the next text/code/symbol token | `next_token_loss` |
| Paired contrastive alignment | Align correctly paired image/text or audio/text embeddings | `symmetric_contrastive_loss` |
| Masked feature reconstruction | Reconstruct held-out feature values | `feature_reconstruction_loss` |
| Temporal-order classification | Learn ordering information from sampled video/audio segments | `temporal_order_loss` |
| Graph link prediction | Predict labelled candidate edges | `graph_link_prediction_loss` |

The contrastive objective assumes that each row in the left batch is paired with the same row in the right batch. Incorrect pairings, duplicate identities, or uncurated negatives can corrupt training. The caller must establish pairing from trusted sample IDs and the approved manifest.

## Important missing pieces

- A production media decoder and deterministic preprocessing for image, audio, video, MIDI, PDF/DOCX, 3D and scientific formats.
- Modality-specific prediction heads and task-specific batch collation.
- A unified AAIA-verified dataset loader that binds every tensor to its sample receipt.
- A real train/validation/test split with source-level leakage prevention.
- A training orchestrator that applies multiple losses to the shared model and reports per-task metrics.
- A real approved dataset and an independent held-out evaluation corpus.

The current objective suite is deliberately framework-level. It does not silently fetch data, accept arbitrary web material, or start a training run.

## Training readiness

AURORA is **not ready for its first multimodal training run**. No approved multimodal corpus or held-out evaluation set has been supplied. The next milestone is the AAIA-bound dataset loader and training orchestrator, followed by smoke tests on synthetic fixtures only. Synthetic fixtures test code paths; they are not training data and cannot establish model capability.

Before a real run, each training sample must have a verified content hash and a human-reviewed source/permission, privacy, safety and quality record. The held-out evaluation data must be kept separate from training and must not be used to tune against repeatedly.


## Predictive latent learning (V-JEPA-inspired research adaptation)

AURORA now includes an experimental representation-space prediction loss,
`latent_prediction_loss`, based on the high-level JEPA idea of predicting
target representations rather than reconstructing raw pixels or samples.

- Inputs are aligned `[batch, time, feature]` prediction and target tensors.
- The target branch is detached so gradients do not flow into the supplied
  target representations through this loss.
- An optional boolean `[batch, time]` mask restricts loss to selected target
  positions.
- Optional feature normalisation reduces sensitivity to representation scale.

This is an **AURORA-authored research adaptation of a published learning
principle**, not copied V-JEPA source code and not a complete V-JEPA 2
implementation. It does not yet implement a context/target video encoder pair,
multi-block masking, a Transformer predictor, action conditioning, or the
upstream training/evaluation recipe. It is not trained and does not establish
video understanding or world-model capability.

Next integration work must build and benchmark a paired context/target pathway
on permitted video data, with source-isolated splits and temporal evaluation.
