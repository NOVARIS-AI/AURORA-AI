# AURORA 0.1 — Initial Architecture

## Objective

Build an independently trainable language-model baseline whose parameters are initialised by AURORA code, updated by a documented training run, saved as a checkpoint, and loaded by AURORA's own inference entry point.

## Baseline design

- **Model family:** decoder-only Transformer.
- **Objective:** autoregressive next-byte prediction.
- **Tokenizer:** UTF-8 byte mapping, IDs 0–255.
- **Attention:** causal self-attention; future positions are masked.
- **Parameters:** random initialisation; token embedding and output projection share weights.
- **Runtime:** PyTorch, CPU or CUDA where available.
- **Checkpoint:** model configuration, state dictionary, seed, step count, and corpus byte count.

The first default model is intentionally small (128-dimensional hidden states, four attention heads, four layers, 128-byte context). It is a baseline for engineering and measurement, not an attempt to train a frontier-scale model on a phone.

## Learning-system roadmap

The longer-term design has six cooperating subsystems:

1. **Foundation Learning Engine** — architecture, tokenisation, pretraining and fine-tuning.
2. **Software Integration Engine** — controlled interfaces to tools and task environments.
3. **Experience Learning Engine** — collection and review of demonstrations, feedback and task outcomes.
4. **Knowledge and Memory Engine** — retrieval and structured storage, evaluated separately from model weights.
5. **Continuous Improvement Engine** — verified data curation, training, optimisation and versioning.
6. **Intelligence Evaluation Engine** — fixed benchmarks, regression tests and independent capability reports.

Software access does not automatically update neural-network weights. Any experience intended to train the model must pass a provenance, quality, permission and validation process before becoming a training example.

## Experimental discipline

Every experiment should record:
- source commit and configuration;
- dataset identity, licence, provenance, and preprocessing;
- random seed and compute environment;
- training steps, runtime, memory use, and loss;
- evaluation dataset/version and results;
- known limitations and whether the result is reproducible.

Do not compare models using different data splits or hidden evaluation contamination. Keep a held-out evaluation set separate from training data.

## Independent evaluation rule

Core model tests must run without third-party AI-provider APIs. External models may be studied in a separate research track, but their outputs must never be presented as AURORA's own inference or independent capability.

## Known limitations of v0.1

- Byte-level tokenisation is simple but sequence-inefficient.
- The baseline has no pretrained knowledge.
- A tiny training corpus will cause memorisation and poor generalisation.
- The training script is a single-process prototype, not a distributed training system.
- No retrieval, tool execution, multimodal support, or continual-learning pipeline is implemented yet.
- Checkpoints are local outputs and should be stored in an appropriate artifact store, not committed to Git.

## Next engineering milestones

1. Run unit tests and a tiny synthetic-corpus smoke test.
2. Add validation loss and a repeatable benchmark harness.
3. Add experiment manifests and checkpoint metadata validation.
4. Compare byte tokenisation with a trained subword tokenizer.
5. Profile CPU and free-cloud runs before increasing model size.
