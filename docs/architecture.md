# AURORA 0.1 — Initial Architecture

## Objective

Build an independently trainable language-model baseline whose parameters are initialised by AURORA code, updated by documented training runs, saved as checkpoints, and loaded by AURORA's own inference entry point. Extend this foundation into a hybrid learning system combining traditional model training with software-enabled knowledge acquisition and experience-based learning.

## Baseline design

- **Model family:** decoder-only Transformer.
- **Objective:** autoregressive next-byte prediction.
- **Tokenizer:** UTF-8 byte mapping, IDs 0–255.
- **Attention:** causal self-attention; future positions are masked.
- **Parameters:** random initialisation; token embedding and output projection share weights.
- **Runtime:** PyTorch, CPU or CUDA where available.
- **Checkpoint:** model configuration, state dictionary, seed, step count, and corpus byte count.

The first default model is intentionally small (128-dimensional hidden states, four attention heads, four layers, 128-byte context). It is a baseline for engineering and measurement, not an attempt to train a frontier-scale model on a phone.

## Integrated hybrid learning architecture

AURORA's intended learning strategy combines:

1. **Foundation Learning Engine** — architecture, tokenisation, pretraining and fine-tuning.
2. **Software Capability Environment** — controlled interfaces to internet research, documents, data processing, and task tools.
3. **Experience Learning Engine** — demonstrations, feedback, outcomes and corrections that teach the model how to use capabilities.
4. **Knowledge Ocean and River** — broad permitted raw-information intake followed by normalisation, grouping, claim extraction, evidence comparison, verification and uncertainty labelling.
5. **Knowledge Reservoir** — provenance-preserving external knowledge storage and retrieval, kept separate from neural-network weights.
6. **Continuous Improvement Engine** — reviewed dataset construction, continued pretraining or fine-tuning, checkpoint versioning and rollback.
7. **Intelligence Evaluation Engine** — independent benchmarks, tool-use tests, regression tests and capability reports.

The detailed lifecycle and research protocol are defined in [the hybrid training and autonomous learning architecture](hybrid-training-and-autonomous-learning.md).

## Core design distinction

Software supplies capabilities and a safe environment. Algorithms define tasks, procedures, feedback, data quality and evaluation. The AURORA model learns how and when to use available capabilities through instruction, demonstrations, practice and training.

Software access, browsing, retrieval, and stored knowledge do **not** automatically update neural-network weights. Model weights change only through an explicit, recorded training or fine-tuning run. A candidate checkpoint must pass independent evaluation before it can replace an approved checkpoint.

Deterministic security, permission, provenance, hashing and dataset-integrity controls remain enforced by software; they are not delegated to model judgement.

## Experimental discipline

Every experiment should record:
- source commit and configuration;
- dataset identity, licence, provenance, permission basis, and preprocessing;
- random seed and compute environment;
- training steps, runtime, memory use, and loss;
- evaluation dataset/version and results;
- known limitations and whether the result is reproducible.

Do not compare models using different data splits or hidden evaluation contamination. Keep held-out evaluation data separate from training and prompt-development data.

## Independent evaluation rule

Core model tests must run without third-party AI-provider APIs. External models may be studied in a separate research track, but their outputs must never be presented as AURORA's own inference or independent capability. Evaluate the model without tools separately from the integrated model-plus-tools system.

## Known limitations of v0.1

- Byte-level tokenisation is simple but sequence-inefficient.
- The baseline has no pretrained knowledge.
- A tiny training corpus will cause memorisation and poor generalisation.
- The training script is a single-process prototype, not a distributed training system.
- No retrieval, internet acquisition, tool execution, multimodal support, or continual-learning pipeline is implemented yet.
- Checkpoints are local outputs and should be stored in an appropriate artifact store, not committed to Git.

## Next engineering milestones

1. Run unit tests and a tiny end-to-end synthetic-corpus smoke test.
2. Verify checkpoint reload, evaluation, data-split integrity and reproducibility.
3. Compare byte tokenisation with a trained subword tokenizer.
4. Define a least-privilege, typed software tool protocol.
5. Prototype read-only research and provenance-preserving Knowledge Ocean intake.
6. Implement Knowledge River processing and evidence-linked classification.
7. Build a reviewed experience-to-training-data pipeline.
8. Evaluate tool-use learning and model-only versus tool-augmented performance.
9. Profile CPU and permitted cloud runs before increasing model size.
