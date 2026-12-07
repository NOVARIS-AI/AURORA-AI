# AURORA Multimodal Architecture Reference Study

**Status:** research blueprint; no multimodal training or model integration is claimed by this document.

## 1. Design correction

The eight modality labels previously listed were broad planning buckets, not a complete inventory of what a foundation model can perceive, represent, predict, or generate. AURORA's modality taxonomy is now explicitly **open-world and extensible**. New sensor families, signal formats, scientific representations, action streams, and future modalities can be added through versioned research review.

A modality is not merely a file extension. It is a structured signal with its own semantics, sampling behavior, coordinate system, units, timing, missingness patterns, and valid transformations. AURORA must preserve those properties rather than flatten every input into undifferentiated text tokens.

## 2. Reference-model study

These references are design evidence, not templates to copy wholesale.

| Reference | What it demonstrates | Research lesson for AURORA | Important limitation |
|---|---|---|---|
| **Qwen3-Omni / Qwen2.5-Omni** | End-to-end text, image, audio and video understanding with speech output; Thinker–Talker design, modality-specific tokenization and time-aligned audio/video handling. | Study specialist pathways coordinated with a shared reasoning core; streaming/chunked inputs; explicit temporal alignment; avoid degrading text ability during multimodal training. | Its public scope does not cover every scientific, tactile, geometric or action representation AURORA may target. |
| **Meta ImageBind** | A shared embedding space across text, image, audio, depth, thermal and IMU, using naturally paired data to connect modalities. | Learn cross-modal bridges from valid pairings; not every pair of modalities needs a direct paired dataset; measure alignment and retrieval separately from generation. | Shared embeddings alone are not a complete generative reasoning model; weak correlations can create ambiguous alignments. |
| **NVIDIA Cosmos 3** | Unified Mixture-of-Transformers approach across language, image, video, audio and action, with reasoning/generation roles and world/action modelling. | Evaluate expert pathways plus shared components; treat action and predicted future states as first-class sequences; connect perception, simulation and action with held-out physical consistency tests. | Physical-AI emphasis is not a substitute for broad linguistic, cultural, scientific and general-purpose knowledge coverage. |
| **Google Gemini Omni** | Multimodal inputs including text, image, audio and video, with video generation/editing grounded in world knowledge. | Study iterative multimodal editing, reference-conditioned generation and consistency across multiple turns. | Public model cards describe a product/task scope, not a complete public specification of internal architecture. |
| **Google DeepMind Genie 4** | Interactive world simulation with evolving scenes, natural-language control and generated ambient audio/dialogue. | Treat world models as temporally evolving state, not just static image/video generation; evaluate persistence, causal coherence and controllability. | A world simulator is a specialised capability and cannot by itself establish general physical truth or broad reasoning. |
| **OpenAI Realtime model/API family** | Low-latency bidirectional speech interaction with text, image and audio pathways. | Study streaming, turn-taking, chunk boundaries, interruption handling and end-to-end speech evaluation. | An API surface is not equivalent to a public foundation-model architecture disclosure. |

## 3. AURORA's expandable modality map

This is a **starter catalogue**, not a closed checklist. The taxonomy must support parent/child categories, compound streams, unknown future types, and multiple encodings for the same underlying signal.

### Communication and symbolic information
- Natural language, multilingual text, scripts, transliteration and dialogue
- Source code, markup, configuration languages and program traces
- Mathematics, equations, proofs, symbolic logic and formal languages
- Tables, spreadsheets, relational records, knowledge graphs and ontologies

### Visual and spatial information
- Images, diagrams, charts, documents and visual layouts
- Video, frame sequences, temporal events and scene changes
- Depth maps, stereo, point clouds, meshes, voxels and 3D geometry
- Spatial poses, trajectories, coordinate frames and scene graphs
- Thermal/infrared and other non-visible imaging

### Sound and temporal signals
- Speech, phonetic/prosodic features and speaker-independent acoustic properties
- Music, rhythm, melody, harmony and symbolic music notation
- Environmental, mechanical, biological and other non-speech audio
- Synchronized audio-video and long-form event streams

### Embodied and interaction signals
- Inertial measurements, motion capture and kinematics
- Touch, pressure, force and haptic signals
- Robotics state, proprioception, sensor fusion and action/control sequences
- Human-computer interaction, GUI state, events and interaction traces

### Scientific, biological and environmental signals
- Physical measurements, laboratory instrument streams and simulations
- Time series, telemetry, logs and event sequences
- Geospatial, GIS, satellite and remote-sensing data
- Biomedical signals such as ECG/EEG and other appropriately governed biosignals
- Molecular structures, chemical representations, protein sequences/structures and genomic data

These categories overlap. For example, a robot demonstration can combine video, audio, depth, force, pose, action tokens and natural-language instruction. A scientific observation may combine a sensor time series, geospatial coordinates, units, uncertainty and a textual protocol. The data model must preserve the joint event, not split it into unrelated files.

## 4. Architecture hypotheses to test

Do not choose one architecture by fashion. Build matched small-scale experiments.

1. **Shared sequence backbone with modality-specific tokenizers/encoders.** Each pathway converts its signal into typed latent/token sequences; a shared backbone learns cross-modal context. Test whether shared representations improve transfer without erasing modality-specific detail.
2. **Mixture-of-Transformers / expert pathways.** Route modality-specific computation through specialised experts while sharing selected attention, memory or reasoning components. Compare quality, compute, routing stability and interference against a dense shared baseline.
3. **Shared embedding bridge.** Learn cross-modal alignment from reliable paired observations, including indirect bridges where justified. Keep alignment, retrieval, understanding and generation as separate evaluated capabilities.
4. **Native temporal interleaving.** Represent audio, video, sensor and action chunks with timestamps, durations and synchronized positional information. Test streaming and long-context alignment.
5. **World-state and action modelling.** Learn state, transition, uncertainty and action-conditioned prediction from safe, validated datasets and simulators. Distinguish prediction from intervention and simulation from observed reality.
6. **Any-to-any generation pathways.** Research which input/output modality combinations are useful and trainable. Do not assume every modality can generate every other modality; require rights-cleared data, valid targets and task-specific evaluations.

A likely research direction is a **hybrid**: shared general reasoning and representation layers, modality-aware encoders/decoders, and optional expert modules for high-complexity streams. This is a hypothesis, not a settled architecture.

## 5. Required data contract

Every multimodal sample should carry, where applicable:

- Stable sample and source identifiers; content hashes; provenance and licence/permission receipts
- Modality and subtype identifiers; encoding/codec and schema version
- Timestamp, duration, frame/sample rate and synchronization metadata
- Units, coordinate reference systems, calibration and sensor/device metadata
- Spatial dimensions, channel layout, tokenization or quantization details
- Pairing/alignment confidence and whether alignment is direct, inferred or unknown
- Missing/corrupt/noisy segment indicators
- Privacy, consent, safety, quality and training-eligibility labels as independent fields

A text caption that points to an image is not automatically a paired training example. A URL to an audio file is not an audio sample. Metadata discovery, actual content ingestion, rights clearance, alignment validation and training approval must be separately recorded.

## 6. Evaluation matrix

For each modality: measure perception/understanding, representation quality, temporal or structural fidelity, generation where relevant, robustness to noise/missing data, and calibration.

For cross-modal tasks: measure retrieval, grounding, compositional reasoning, synchronization, contradiction detection, and whether the model uses the correct signal rather than shortcuts.

For architecture comparisons: hold data, compute budget, training tokens/steps, and evaluation splits as constant as practical. Report per-modality gains and regressions, cross-modal transfer, throughput, memory, latency and training stability. Keep source-isolated and contamination-controlled held-out evaluations.

## 7. Proposed research sequence

- **R0 — Reference audit:** extract capabilities, architectures disclosed publicly, data types, objectives, evaluation suites, licences and known limitations from multiple model families.
- **R1 — Open modality ontology:** version the expandable taxonomy and canonical typed sample contracts.
- **R2 — Data adapters and validators:** implement modality-specific ingestion, decoding, integrity, alignment and rights checks; initially run validation without training.
- **R3 — Small pathway prototypes:** compare shared encoder, expert pathway and embedding-bridge baselines on a few rights-cleared representative tasks.
- **R4 — Cross-modal experiments:** train and evaluate paired/unpaired alignment, temporal synchronization and joint reasoning.
- **R5 — Unified architecture decision:** select based on measured transfer, quality, compute and regression results.
- **R6 — Scaled multimodal training:** only after compute, data rights, evaluation and reproducibility gates are satisfied.

## 8. Source references

- Qwen3-Omni repository and technical material: https://github.com/QwenLM/Qwen3-Omni
- Qwen2.5-Omni technical report: https://arxiv.org/abs/2503.20215
- Meta ImageBind paper: https://arxiv.org/abs/2305.05665
- Meta ImageBind repository: https://github.com/facebookresearch/ImageBind
- NVIDIA Cosmos 3 technical report: https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf
- NVIDIA Cosmos repository: https://github.com/NVIDIA/cosmos
- Google DeepMind Gemini Omni: https://deepmind.google/models/gemini-omni/
- Google DeepMind Genie 4: https://deepmind.google/models/genie/
- OpenAI Realtime API overview: https://developers.openai.com/api/reference/realtime-beta/overview

## 9. Current implementation boundary

The constitution now records an open-world modality taxonomy and the reference-study policy. This document is a research blueprint. It does **not** mean AURORA already has encoders, decoders, datasets, trained pathways, streaming support, a world model, or any demonstrated multimodal capability. Those require separate code, data, training runs and held-out evaluation.
