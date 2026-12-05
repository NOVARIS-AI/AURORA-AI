# AURORA 0.1

**An independent AI-model research project.** AURORA is being developed around its own model architecture, tokenizer, trainable weights, inference runtime, learning systems, and evaluation—not as a frontend that forwards prompts to another AI provider.

> **Current status:** foundation prototype. The first implementation is deliberately small and educational. It proves the end-to-end mechanics of an independently initialised language model; it is not yet a capable general-purpose assistant.

## Principles

- **Own weights:** the baseline model starts from random initialisation and learns only through its own training run.
- **Provider-independent core:** the model and its tests do not call commercial AI APIs.
- **Evidence before claims:** every capability must be measured and documented.
- **Small, reproducible experiments:** configurations, seeds, data provenance, and evaluation results should be recorded.
- **Hardware-aware:** begin with a small CPU-compatible prototype; use temporary free compute only when available and permitted.

## First prototype

The initial baseline is a small decoder-only Transformer with:
- UTF-8 byte tokenisation (256 token IDs; no external tokenizer download);
- causal self-attention and next-byte prediction;
- a configurable context length and model width;
- a simple training script and checkpoint format;
- a local generation script and basic tests.

This is a starting point for experiments, not a claim that a small model trained on a tiny corpus will have broad knowledge or reasoning ability.

## Quick start

Python 3.10+ is recommended. Install PyTorch for your platform first, then install the project:

```bash
python -m pip install -e ".[dev]"
```

Prepare a plain-text training corpus that you have permission to use:

```bash
python scripts/train.py --data path/to/your_training_text.txt --steps 1000
```

The default configuration is intentionally small. Training writes a checkpoint to `checkpoints/aurora-0.1.pt`.

Generate from a prompt:

```bash
python scripts/generate.py --checkpoint checkpoints/aurora-0.1.pt --prompt "AURORA is"
```

Evaluate a checkpoint on a separate corpus that was not used for training:

```bash
python scripts/evaluate.py --checkpoint checkpoints/aurora-0.1.pt --data path/to/held_out_corpus.txt
```

Run tests:

```bash
pytest
```

## Repository map

- `aurora/`: model configuration, byte tokenizer, Transformer, data utilities, and evaluation primitives.
- `scripts/`: training, inference, and held-out evaluation entry points.
- `tests/`: automated correctness checks.
- `docs/`: architecture decisions and research notes.
- `configs/`: versioned experiment configurations.
- `experiments/`: local experiment records (do not commit private or restricted datasets).
- Training datasets are external inputs and should stay outside the repository; `.gitignore` excludes a local `data/` directory to reduce accidental uploads.

## Data and safety

Use datasets with clear licences and provenance. Do not upload private, personal, copyrighted, or otherwise restricted data without the necessary rights and safeguards. Never commit API keys, passwords, access tokens, or private credentials. Large datasets and model checkpoints should not be committed to ordinary Git history.

## Roadmap

1. Establish a reproducible baseline and verify training/inference.
2. Build rigorous held-out evaluation and benchmark reports.
3. Study efficient architectures and compare alternatives.
4. Build a verified experience-to-training-data pipeline.
5. Add memory/retrieval as a separately evaluated subsystem.
6. Optimise training and inference for available hardware.

See [the architecture note](docs/architecture.md) for the initial design and limitations.
