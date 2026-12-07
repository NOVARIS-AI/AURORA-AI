# AURORA Reference-Model Integration Plan

**Status:** first-wave upstream commits audited and pinned; optional runtime adapters committed; no upstream repository has been forked or vendored yet.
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
- Verified upstream commit: `e4235853125589c789f06a2dd83e9f4126df5e9d` (reviewed README, official Transformers loader in `web_demo.py`, captioner loader, and Apache-2.0 LICENSE). The upstream README identifies `Qwen3OmniMoeForConditionalGeneration` and `Qwen3OmniMoeProcessor` and recommends Transformers >=5.2.0.
- AURORA implementation: `load_qwen3_omni()` lazily loads those official Transformers classes. It does not download weights until called, and the caller must independently approve the exact checkpoint and hardware requirements. No weights imported or tested against a live checkpoint.

### 2. V-JEPA 2 — predictive visual/video representation learning

- Upstream: https://github.com/facebookresearch/vjepa2
- Role: reference for self-supervised video representation learning, masked latent prediction, and action anticipation. The upstream project also describes an action-conditioned V-JEPA 2-AC direction.
- Candidate AURORA learning targets: predictive latent objectives, temporal consistency, masked prediction, and evaluation of learned representations before attaching task-specific heads.
- Code licence: majority MIT; the upstream README identifies specific dataset utility files under Apache-2.0. Preserve per-file notices and check all transitive components before copying.
- Checkpoint/data status: not approved by this plan. Verify each exact checkpoint and dataset's terms independently; do not assume the code licence applies to them.
- Verified upstream commit: `204698b45b3712590f06245fbfba32d3be539812` (reviewed README, LICENSE, `src/models/vision_transformer.py`, `src/models/predictor.py`, and `src/models/ac_predictor.py`). The README documents a Hugging Face `AutoVideoProcessor` + `AutoModel` inference route.
- AURORA implementation: `VJEPA2VideoAdapter` uses that Hugging Face loading boundary and maps token features into `EncodedModality`; an explicit projection is required when upstream and AURORA hidden widths differ. It freezes the upstream encoder by default. Frame timestamps are not falsely assigned to patch tokens: when lengths differ, source frame times remain in segment metadata until a valid alignment method is implemented.
- No V-JEPA weights have been downloaded, and no live checkpoint inference has been run.

### 3. DreamerV3 — learned dynamics and imagined-trajectory research

- Upstream: https://github.com/danijar/dreamerv3
- Role: reference for learning a latent world model and using imagined trajectories for controlled model-based learning.
- Candidate AURORA learning targets: latent dynamics, prediction of future representations/rewards, and offline or sandboxed simulation evaluation.
- Code licence: MIT.
- Important boundary: this is a reinforcement-learning implementation, not a general-purpose multimodal foundation model. Use it as a later-stage world-model research reference; do not add open-ended autonomous execution to the current foundation pretraining loop.
- Verified upstream commit: `e01491fad6434b2245a3b8ca201dd7faedcc458c` (reviewed README, MIT LICENSE, `dreamerv3/agent.py`, `dreamerv3/rssm.py`, and `dreamerv3/configs.yaml`). The implementation is JAX-based and combines a recurrent state-space world model with actor-critic learning from imagined trajectories.
- Decision: retain DreamerV3 as a later-stage dynamics/simulation reference. No Dreamer code is imported into the PyTorch AURORA core in this step; a cross-framework bridge would add complexity before AURORA's shared multimodal token and training contracts are ready.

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


## Implemented optional reference boundary (2026-12-07)

- `aurora/reference_integrations.py` adds lazy Qwen3-Omni loading and a Hugging Face V-JEPA 2 video adapter.
- `tests/test_reference_integrations.py` checks lazy class loading, the common encoded-modality contract, frozen-encoder behavior, projection-width validation, and honest timestamp handling using mocked upstream classes. These tests do not prove live checkpoint compatibility.
- `pyproject.toml` adds a separate `references` extra (`transformers>=5.2.0`, `accelerate>=1.0`). The base AURORA install remains free of those dependencies.
- The exact upstream commit pins and reviewed paths are recorded in `configs/reference-models.json`.
- DreamerV3 remains deferred to the later world-model stage; its JAX training stack is not mixed into the current PyTorch core.
- No upstream source files were copied, no organization forks were created, no checkpoints were downloaded, and no model training was started. The wrappers are integration seams, not proof of AURORA capabilities.

## General-purpose feature adapter extension (2026-12-07)

- `TransformersFeatureAdapter` now provides a shared, optional Hugging Face `AutoProcessor` + `AutoModel` bridge for modality-specific checkpoints beyond video. A caller selects the modality name and supplies the processor's native input fields; examples include text, image, audio, speech, and music checkpoints where the selected model exposes sequence hidden states.
- The bridge accepts only rank-three sequence features. It rejects pooled-only outputs and task logits rather than misrepresenting them as shared token sequences. It preserves a compatible attention mask, supports an explicit width projection, freezes upstream encoders by default, and keeps source timestamps as metadata when no valid token-time alignment is available.
- The same adapter contract can be registered for multiple modality names with different checkpoints/processors. It does not make every checkpoint compatible: processor field names, output semantics, sampling rates, image/video layouts, and licensing must be validated per exact model.
- This is an interoperability layer, not an encoder trained by AURORA. It does not cover all modalities: scientific, biological, geospatial, sensor, graph, 3D, robotics/action and other structured domains still need domain-aware encoders and decoders. Nor does it provide native image/audio/music/video generation.
- Mocked contract tests were added. They verify processor/model routing, sequence feature validation, padding masks, timestamp provenance, and pooled-output rejection; live checkpoints remain untested.

## Native structured-domain encoder expansion (2026-12-07)

AURORA now has two additional trainable research encoders in `aurora/multimodal_encoders.py`:

- `GraphStructureEncoder` maps padded batches of directed graphs into node-token sequences. It performs separate incoming and outgoing message aggregation, retains node masks, and records graph type, node/edge counts, and optional feature-schema provenance. This is a baseline for molecular, biological, knowledge, social, infrastructure, and other graph-shaped data; each domain still needs its own feature schema and evaluations.
- `PointCloud3DEncoder` maps 3D coordinates plus optional point attributes into point-token sequences. Fourier coordinate features preserve geometric information, and the caller must declare coordinate frame and units. It does not silently normalize physical scale.

Both encoders emit the existing `EncodedModality` contract and are suitable for the shared multimodal pathway. Tests cover shape/mask handling, directed edge metadata, padded-node rejection, coordinate provenance, and invalid inputs.

These are trainable input encoders only. They do not yet provide graph generation, molecular validity, mesh/voxel reconstruction, 3D scene synthesis, or domain-specific scientific reasoning. Those require matching output decoders, task objectives, licensed datasets, and benchmark suites before capability claims.

