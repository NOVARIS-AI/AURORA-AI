# AURORA 0.1

**An independent AI-model research project.** AURORA is being developed around its own model architecture, tokenizer, trainable weights, inference runtime, learning systems, and evaluation—not as a frontend that forwards prompts to another AI provider.

> **Current status:** foundation prototype. The first implementation is deliberately small and educational. It proves the end-to-end mechanics of an independently initialised language model; it is not yet a capable general-purpose assistant.

## Principles

- **Own weights:** the baseline model starts from random initialisation and learns only through its own training run.
- **Provider-independent core:** the model and its tests do not call commercial AI APIs.
- **Evidence before claims:** every capability must be measured and documented.
- **Small, reproducible experiments:** configurations, seeds, data provenance, and evaluation results should be recorded.
- **Hybrid capability strategy:** train AURORA's own model and integrate approved software through explicit tools; do not confuse tool access with model learning.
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

## Architecture Laboratory

Run controlled width/depth experiments using the documented protocol in [the Architecture Laboratory guide](docs/architecture-lab.md). Remember that equal steps and batch sizes do not imply equal compute.

## Supervised chat fine-tuning

After pretraining a base checkpoint, fine-tune AURORA on a rights-cleared JSONL conversation dataset. The training objective scores assistant response bytes while masking user/prompt bytes:

```bash
python scripts/finetune_chat.py \
  --base-checkpoint checkpoints/aurora-0.1.pt \
  --train-data data/chat-train.jsonl \
  --eval-data data/chat-validation.jsonl \
  --steps 1000 \
  --data-source "documented dataset source" \
  --data-license "exact licence" \
  --data-permission "permission basis"
```

See [the chat fine-tuning guide](docs/chat-finetuning.md) for the JSONL format, validation rules and limitations. Small toy datasets are smoke tests, not evidence of general dialogue competence.

## Hybrid learning and software integration

AURORA's planned direction combines independent model training with software integration and a carefully reviewed experience-to-training pipeline. [Read the hybrid learning and agent capability roadmap](docs/software-integration-and-agent-roadmap.md). OpenClaw-inspired agent abilities are a planning reference only; they are not implemented in the current prototype.

## Repository map

- `aurora/`: model, tokenizer, data, evaluation and research primitives.
- `scripts/`: training, generation, evaluation, research and local chat commands.
- `configs/`: versioned training and architecture experiment configurations.
- `tests/`: automated correctness checks.
- `docs/`: architecture, research methodology and capability roadmap.
- Local datasets, checkpoints and experiment outputs are excluded from Git where appropriate.

## Data and safety

Use datasets with clear licences and provenance. Do not upload private, personal, copyrighted, or otherwise restricted data without the necessary rights and safeguards. Never commit credentials. Keep large datasets and checkpoints outside ordinary Git history.

## Roadmap

1. Stabilise and verify the reproducible model, training, inference and local-chat foundations.
2. Audit and repair current CI failures using their actual error output.
3. Continue rigorous held-out evaluation and architecture experiments.
4. Define a least-privilege software integration and agent-tool protocol.
5. Build a verified experience-to-training-data pipeline.
6. Add memory/retrieval as a separately evaluated subsystem.
7. Optimise training and inference for available hardware.
