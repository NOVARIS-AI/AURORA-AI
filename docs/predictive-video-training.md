# Predictive video training pathway

The AURORA-authored experimental learner in `aurora/predictive_video.py` now has a reusable training runtime in `aurora/predictive_video_training.py`.

## Dataset adapter contract

A dataset adapter yields one mapping per batch with:

- `context_frames`: floating point `[B,Tc,C,H,W]` frames.
- `target_frames`: floating point `[B,Tt,C,H,W]` future frames.
- `context_timestamps_seconds`: `[Tc]` or `[B,Tc]`, strictly increasing.
- `target_timestamps_seconds`: `[Tt]` or `[B,Tt]`, strictly increasing and strictly later than the context clip.
- Optional `target_mask`: boolean `[B,Ttarget_tokens]` selecting target patch tokens for the objective.

The adapter is responsible for deterministic decoding/sampling, consistent frame transforms, source IDs, split isolation, rights receipts, and dataset provenance. The training runtime intentionally does not crawl, download, decode, or declare any data eligible.

## Running from Python

Create fresh train/validation iterators through factories, then call `train_predictive_video` with a `VideoPredictiveLearner`. It supports AdamW, gradient accumulation (including a short final accumulation group), gradient clipping, validation-only epochs, device selection, and atomic epoch checkpoints. The checkpoint contains model/optimizer state and run metadata, not the dataset itself.

## Current boundary

This is a trainable experimental video representation pathway, not general video understanding, video generation, action anticipation, or a trained AURORA foundation model. The objective and architecture are AURORA-authored and JEPA-inspired; no V-JEPA source or checkpoint is included. Dataset governance and actual training remain separate prerequisites. Unit tests are committed but require CI or local execution before the pathway is considered verified.
