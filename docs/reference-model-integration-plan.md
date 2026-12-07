# AURORA Reference-Model Integration Plan

**Status:** research-backed integration plan; no upstream repository has been forked or vendored yet.
**Scope:** reusable research implementations for AURORA's own globally scoped, open-world multimodal foundation model. These references are building blocks and evaluation baselines, not AURORA's identity or final modality boundary.

## Integration rules

1. AURORA retains its own tokenizer, trainable foundation weights, shared representation objectives, training pipeline, and capability evaluations.
2. Reuse upstream code at explicit boundaries. Do not combine unrelated repositories into one runtime or silently replace AURORA's model with a routed collection of third-party models.
3. Review code, model weights/checkpoints, training data, and evaluation data as separate licence/provenance objects. A permissive code licence does not automatically grant rights to every checkpoint or dataset.
4. Pin every upstream to an immutable commit before importing code. Preserve upstream notices, licence files, and attribution; mark every modified file.
5. Keep large checkpoints and datasets outside the Git repository. Do not download or commit them without a separate storage, compute, provenance, and rights review.
6. All imports must be optional and isolated. The core AURORA package must remain importable without heavyweight reference-model dependencies.
7. Every integration must have a small reproducible adapter test and a benchmark against an AURORA-native baseline. Imported architecture is not evidence of a learned AURORA capability.

## Selected first-wave references

### 1. Qwen3-Omni — multimodal architecture study

- Upstream: https://github.com/QwenLM/Qwen3-Omni
- Role: architecture reference for a unified audio/image/video/text system; especially the separation of a multimodal Thinker from a speech-generating Talker and the use of modality-specific encoders/decoders.
- Candidate AURORA learning targets: modality-aware tokenization; interleaved multimodal sequence handling; temporal audio/video alignment; shared semantic representations with specialized output pathways.
- Do not copy wholesale: its full large-scale MoE stack, serving stack, model identity, or inference dependencies.
- Code licence: upstream repository declares Apache-2.0. Retain the licence and notices if code is copied.
- Checkpoint status: the official Hugging Face Qwen3-Omni Instruct model card declares Apache-2.0. Still verify the exact checkpoint card and any additional terms at the point of use. Training-data rights are a separate unresolved review.
- Initial action: architecture study and small, isolated compatibility experiments. No weights imported.

### 2. V-JEPA 2 — predictive visual/video representation learning

- Upstream: https://github.com/facebookresearch/vjepa2
- Role: reference for self-supervised video representation learning, masked latent prediction, and action anticipation. The upstream project also describes an action-conditioned V-JEPA 2-AC direction.
- Candidate AURORA learning targets: predictive latent objectives, temporal consistency, masked prediction, and evaluation of learned representations before attaching task-specific heads.
- Code licence: majority MIT; the upstream README identifies specific dataset utility files under Apache-2.0. Preserve per-file notices and check all transitive components before copying.
- Checkpoint/data status: not approved by this plan. Verify each exact checkpoint and dataset's terms independently; do not assume the code licence applies to them.
- Initial action: inspect model, masking, loss, and evaluation modules; port only a minimal research objective after a dependency and licence audit.

### 3. DreamerV3 — learned dynamics and imagined-trajectory research

- Upstream: https://github.com/danijar/dreamerv3
- Role: reference for learning a latent world model and using imagined trajectories for controlled model-based learning.
- Candidate AURORA learning targets: latent dynamics, prediction of future representations/rewards, and offline or sandboxed simulation evaluation.
- Code licence: MIT.
- Important boundary: this is a reinforcement-learning implementation, not a general-purpose multimodal foundation model. Use it as a later-stage world-model research reference; do not add open-ended autonomous execution to the current foundation pretraining loop.
- Initial action: study its representation, dynamics, and training/evaluation separation. No environment interaction or policy deployment is part of this integration step.

## Deferred references

- TD-MPC2: alternative model-based control reference; compare against DreamerV3 before selecting a second dynamics stack.
- HunyuanVideo and Kandinsky 6: video-generation references; defer code/weight integration until video decoding and synchronized audio objectives are ready for a dedicated licence and compute review.
- OpenSpiel: structured game-theoretic evaluation environments; consider when AURORA's reasoning and decision evaluation stage is active.
- JEPA-WM: do not adopt checkpoints until their exact checkpoint terms are verified; repository code, weights, and training data must be reviewed separately.

## Implementation sequence

1. **Audit (current):** record upstream purpose, architecture boundary, licence status, dependency burden, and data/checkpoint restrictions.
2. **Fork/pin:** create organization-owned forks only after checking upstream licence and repository settings; pin an immutable upstream commit and record upstream remote. If a fork cannot be created through the available GitHub integration, perform it manually in GitHub rather than pretending a fork exists.
3. **Minimal extraction:** add an isolated optional integration package for one selected objective; do not import full training or serving stacks into the AURORA core.
4. **Adapter and test:** test tensor shapes, masks, temporal ordering, numerical stability, gradients, deterministic seeds, and checkpoint compatibility.
5. **Benchmark:** compare against the native AURORA baseline using identical data splits and compute budgets. Record quality, throughput, memory, and failure cases.
6. **Promote or reject:** keep the integration experimental until results and legal review support promotion.

## Current verified boundary

- AURORA's existing multimodal encoder and generation-registry work is scaffolding only.
- No selected upstream code has yet been copied into AURORA.
- No third-party checkpoint has been downloaded or adopted.
- No AURORA multimodal pretraining has started.
- This document does not authorize training on any dataset.


## Predictive video pathway implementation

AURORA now has an independently authored experimental pathway in `aurora/predictive_video.py`:

- A shared `VideoFrameEncoder` encodes an earlier context clip and a later target clip.
- A cross-attention predictor maps context tokens to the target token sequence length.
- The target encoding runs under `torch.no_grad()`; the latent prediction objective therefore updates the context/predictor path without backpropagating through the target pass.
- Strict timestamp ordering prevents accidentally treating a non-future clip as a future-prediction target.
- An optional boolean target-token mask supports selecting only chosen target patches for the latent loss.

The pathway is experimental and AURORA-authored. It is JEPA-inspired at the objective level, not a reproduction of V-JEPA 2's architecture, masking strategy, data pipeline, or training recipe. It has not been trained on video data and does not establish video understanding or action anticipation capability. The new unit tests are committed but must be run in CI or a local PyTorch environment before this pathway is considered verified.
