# AURORA model reference study

**Study date:** 2026-12-05  
**Purpose:** use published model designs as engineering references for AURORA's own independent architecture. This is a design study, not a claim that AURORA matches these systems.

## Reference models and lessons

| Reference | Published design/capability relevant to this study | What AURORA should learn | What AURORA should not assume |
|---|---|---|---|
| OpenAI GPT-4.1 and the broader OpenAI model/API system | GPT-4.1 accepts text and image inputs and produces text; the platform exposes separate speech, transcription, image-generation, and video capabilities/endpoints. | Treat multimodality as a complete system: perception, reasoning, generation, streaming, tools, and evaluation all matter. Keep clear task interfaces and measure latency as well as quality. | Do not mistake a platform's collection of specialised endpoints for one model checkpoint that natively performs every modality. |
| Google Gemini family | Google's multimodal model direction demonstrates long-context, cross-modal interaction and reasoning over mixed media. | Design around mixed-modality context, temporal structure, and cross-modal reasoning rather than isolated image/audio demos. | Do not copy a proprietary architecture whose implementation details are not publicly established. |
| Anthropic Claude family | Current Claude model documentation describes text and image input, text output, vision, multilingual capability, and tool use. | Strong language reasoning, visual understanding, and tool use should share a coherent interaction and safety interface. | Claude's documented image capability does not establish native audio/video generation in the same model. |
| Meta Llama 4 | Uses a Mixture-of-Experts (MoE) language model and early fusion of text and vision tokens; Meta describes a vision encoder adapted to the language backbone. | Early fusion can help the backbone learn joint text/vision representations. A modality encoder can remain specialised while being trained to align with the shared core. MoE is a later scaling option, not a first prototype requirement. | Do not start with a huge MoE. It increases routing, memory, training, and distributed-systems complexity. |
| Alibaba Qwen3-Omni | A natively omni-modal system for text, images, audio, and video. Its published Thinker–Talker design separates multimodal understanding/reasoning from speech generation, with streaming audio-codec output. | Separate the reasoning/perception path from low-latency speech generation where that improves streaming. Use modality-specific representations and explicit temporal/audio token handling. | Do not assume the reported performance or model scale can be reproduced on AURORA's current hardware or data budget. |

## Architecture decision for AURORA

AURORA should use a **modular-native shared-backbone design**:

1. **One shared reasoning backbone** learns across typed sequences. Keep the existing decoder-only text model as a temporary baseline, not the final architecture.
2. **Dedicated modality encoders** convert images, audio, video frames, documents, spatial structures, and scientific data into learned representations. Raw media must not be treated as ordinary UTF-8 text.
3. **Learned projectors/adapters** map encoder outputs into the backbone's hidden width. Each representation carries modality identity and relevant structure such as timestamps, frame boundaries, coordinates, units, and source/sample IDs.
4. **Interleaved multimodal context** lets text, image patches, audio segments, and timestamped video frames appear in one ordered context. This borrows the useful principle of early fusion without forcing all raw modalities through one tokenizer.
5. **Task-specific decoders/heads** handle text, structured outputs, speech/audio, images, video, and spatial outputs. A single universal output head is not a sensible first implementation.
6. **Thinker/Talker-inspired separation** is a later audio-system design: a reasoning/perception path plans content while a streaming speech decoder produces audio. This is an architectural pattern to evaluate, not a requirement to build immediately.
7. **Tool use remains a learned capability plus a controlled runtime.** Tool calls use typed schemas, explicit permissions, observable outcomes, and sandboxing. A tool registry alone does not make the model competent at tool use.
8. **External knowledge remains distinct from model weights.** Knowledge Ocean and Knowledge Rivers support retrieval and curated learning data; retrieval does not silently train the model.

### Why this hybrid is the best starting point

- Pure text-only: too limited for the stated AURORA goal.
- One monolithic raw-media model immediately: too expensive and difficult to debug on current resources.
- A pile of unrelated APIs: creates a wrapper, not an independent model.
- Modular encoders plus a shared trainable backbone: gives AURORA a path from small, testable components toward genuinely joint multimodal training.

## Capability map and acceptance criteria

A modality is not complete because its file can be downloaded or its metadata can be checked. Each track must eventually include a decoder/loader, trainable encoder or representation pathway, objective, evaluation set, and documented governance.

| Track | First real model milestone | Minimum evaluation direction |
|---|---|---|
| Text/language | Train and evaluate the independent backbone on permitted text | held-out next-token loss, instruction/task evaluations |
| Code | Structured code tokens and task examples connected to the backbone | syntax checks, unit tests in a restricted sandbox, held-out coding tasks |
| Mathematics | Structured expressions and solution traces | exact numeric/symbolic checks and held-out problem sets |
| Images/vision | Image decoder + patch/feature encoder + projector | image classification/caption/VQA/OCR and grounding tests |
| Audio/speech | Audio feature encoder + time-aware adapter | speech recognition, audio understanding, speaker-independent evaluation |
| Music | Audio or symbolic music encoder/decoder | structure, rhythm, and held-out audio/symbolic tasks |
| Video | Timestamped frame encoder plus temporal aggregation | event ordering, temporal QA, audio-video alignment |
| Documents/tables | Format parsers feeding structured segments | extraction accuracy, table reasoning, citation/traceability |
| Science/time series | Typed units, schema-aware encoders, deterministic validators | unit consistency, forecasting and domain-held-out tests |
| Spatial/3D | Coordinate-aware representation and geometry decoder | geometric consistency and scene/spatial tasks |
| Tool/action traces | Typed action-observation-result representation | task success, error recovery, permission and safety checks |

## Staged implementation plan

**Stage A — architecture contract (now):** define typed modality segments, fusion boundaries, model interfaces, and tests without pretending encoders exist.

**Stage B — first trainable non-text pathway:** choose one tractable modality after reviewing dependency, dataset rights, compute, and evaluation needs. Images are a reasonable first perception track, but the choice must be supported by a feasible dataset and tests.

**Stage C — cross-modal alignment:** train the projector and shared backbone on paired permitted text/media examples. Keep modality-specific and mixed-modality evaluations separate to detect regressions.

**Stage D — additional modalities:** add audio, then video using timestamped audio/frame segments; add structured science/spatial tracks through their own representations and verifiers.

**Stage E — generation heads and streaming:** implement speech/audio and image/video generation as separately evaluated decoders. Evaluate a Thinker/Talker-style split for low-latency speech.

**Stage F — scale only after evidence:** consider MoE, distributed training, longer contexts, and larger datasets only after stable small-scale results and a verified compute plan.

## Data and evaluation rules

- All training candidates, including synthetic or model-generated examples, pass the universal AAIA review and exact-hash receipt process.
- A source being public or downloadable is not proof of training permission.
- Keep training, validation, and held-out evaluation samples separate at source/entity level where leakage is possible.
- Record dataset versions, hashes, licences/permission evidence, preprocessing versions, random seeds, compute budget, checkpoints, and metrics.
- Never use a benchmark's test split as training material.
- Compare against simple baselines and report failures, uncertainty, and per-modality regressions.
- No model output, crawler result, or automated score can self-approve its own training data.

## Current reality

The repository currently has a small byte-level text Transformer, modality metadata catalogue, and AAIA-gated staging intake. It does **not** yet have a trained checkpoint, image/audio/video encoder, multimodal fusion layers, modality-specific generation heads, or a completed multimodal training run. The next implementation work must create and test the architecture contract before claiming native multimodal support.

## Primary references

- OpenAI, GPT-4.1 model documentation: https://developers.openai.com/api/docs/models/gpt-4.1
- OpenAI, GPT-4.1 announcement and vision evaluation discussion: https://openai.com/index/gpt-4-1/
- Google, Gemini model documentation: https://ai.google.dev/gemini-api/docs/models
- Anthropic, Claude models overview: https://platform.claude.com/docs/en/models/overview
- Meta, Llama 4 multimodal architecture announcement: https://ai.meta.com/blog/llama-4-multimodal-intelligence/
- Alibaba, Qwen3-Omni technical report: https://arxiv.org/abs/2509.17765
- Alibaba, Qwen3-Omni implementation and model documentation: https://github.com/QwenLM/Qwen3-Omni
