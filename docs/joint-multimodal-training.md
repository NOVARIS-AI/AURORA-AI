# Joint multimodal training

AURORA now has an open-world joint alignment trainer in `aurora/joint_multimodal_training.py`. It accepts any two or more registered encoders that return the existing `EncodedModality` contract. The trainer pools valid tokens, projects each modality into a shared alignment space, and applies symmetric in-batch contrastive learning to every modality pair.

## Why this is not a video-only design

The trainer is modality-agnostic. Existing image, audio, sensor/time-series, and video encoders can be registered, and future text, 3D, spatial, scientific, biological, action, music, or other encoders can join by implementing the same output contract. The modality registry remains open-ended.

## Batch requirements

Each batch is a mapping from registered modality names to that encoder's inputs. Paired examples at the same batch index must refer to corresponding semantic content. Every modality must have the same batch size and at least two examples (InfoNCE needs negatives). Dataset adapters remain responsible for timestamp synchronization, stable cross-modal IDs, split isolation, provenance, consent/rights receipts, and deterministic preprocessing.

## Runtime

`train_joint_multimodal` accepts train/validation batch factories, epochs, device, learning rate, gradient accumulation, and optional atomic checkpoint path. The lower-level `run_joint_multimodal_epoch` supports training or evaluation.

## Important limits

This is an experimental cross-modal alignment lane, not the complete AURORA foundation-model trainer. It does not yet provide modality-specific generative decoders, synchronized audio/video generation, universal tokenization, distributed training, or a globally curated multimodal corpus. A paired contrastive objective is one component among predictive, reconstruction, autoregressive, diffusion/flow, and task-specific objectives; it is not a universal objective for every modality. No dataset is downloaded or automatically approved and no training is started by committing this code.
