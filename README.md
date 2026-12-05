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

The initial baseline is a small decoder-only Transformer with UTF-8 byte tokenisation, causal self-attention, next-byte prediction, local training and generation, and held-out evaluation. It is a research starting point, not a claim of broad knowledge or reasoning ability.

## Quick start

Install PyTorch for your platform, then install the project:

```bash
python -m pip install -e ".[dev]"
```

Train with the tiny configuration:

```bash
python scripts/train.py --config configs/tiny.json --data path/to/permitted_training_text.txt
```

Generate text:

```bash
python scripts/generate.py --checkpoint checkpoints/aurora-0.1.pt --prompt "AURORA is"
```

Start a local terminal chat:

```bash
python scripts/chat.py --checkpoint checkpoints/aurora-0.1.pt
```

See [local chat limitations](docs/local-chat.md) before interpreting its replies.

Evaluate on an independent corpus:

```bash
python scripts/evaluate.py --checkpoint checkpoints/aurora-0.1.pt --data path/to/held_out_text.txt
```

## Intelligence Research Engine

Benchmark a checkpoint against uniform and training-unigram baselines:

```bash
python scripts/research.py run \
  --checkpoint checkpoints/aurora-0.1.pt \
  --train-data path/to/training.txt \
  --eval-data path/to/held-out.txt
```

Create a comparison report:

```bash
python scripts/research.py report
```

See [the research protocol](docs/intelligence-research-engine.md) for methodology and limitations.

## Repository map

- `aurora/`: model, tokenizer, data, evaluation and research primitives.
- `scripts/`: training, generation, evaluation and research commands.
- `configs/`: versioned training and architecture experiment configurations.
- `tests/`: automated correctness checks.
- `docs/`: architecture and research methodology.
- Local datasets, checkpoints and experiment outputs are excluded from Git where appropriate.

## Data and safety

Use datasets with clear licences and provenance. Do not upload private, personal, copyrighted, or otherwise restricted data without the necessary rights and safeguards. Never commit credentials. Keep large datasets and checkpoints outside ordinary Git history.

## Roadmap

1. Establish a reproducible baseline and verify training/inference.
2. Build rigorous held-out evaluation and benchmark reports.
3. Study efficient architectures and compare alternatives.
4. Build a verified experience-to-training-data pipeline.
5. Add memory/retrieval as a separately evaluated subsystem.
6. Optimise training and inference for available hardware.
