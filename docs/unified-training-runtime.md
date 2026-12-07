# Unified foundation-model training runtime

## Scope

\`aurora/unified_training.py\` is the first single-node training path for the experimental RMSNorm/RoPE/GQA/SwiGLU candidate. The existing byte-v1 trainer remains available and unchanged. This is a unified experiment interface direction, not yet a distributed multi-architecture training platform.

## Run command

Install the optional tokenizer dependency:

    python -m pip install -e '.[tokenization]'

Then provide a versioned SentencePiece model whose vocabulary size exactly matches the model config, a source-isolated corpus manifest, the corpus root, and a separate exact-sample rights receipt:

    python scripts/train_modern_foundation.py \
      --config configs/model-modern-70m-research.json \
      --tokenizer-model path/to/aurora-spm.model \
      --manifest path/to/training-manifest.json \
      --corpus-root path/to/corpus \
      --rights-report path/to/rights-clearance.json \
      --output-dir runs/modern-70m \
      --device auto

The standard path requires the corpus quality audit to report sufficient actual text volume (at least 10 MB and at least 100 documents longer than the configured context). A small engineering experiment requires the explicit \`--allow-small-corpus-experiment\` flag and is limited to 20 optimizer steps. It is not meaningful pretraining.

## Safeguards and behavior

- Every sample must pass the existing manifest integrity and source-isolated split checks.
- The exact train, validation and test sample bytes are checked against the external rights receipt before tokenization/training.
- Rights checks validate supplied evidence structure and exact hashes; they do not authenticate the issuer or certify legal permission.
- Each document is tokenized independently; sequences never cross document boundaries.
- The SentencePiece vocabulary size must exactly match the model embedding size.
- Training uses AdamW, warmup plus cosine decay, gradient accumulation, clipping, BF16/FP16 autocast where supported, and finite-loss/gradient checks.
- Latest and best checkpoints are atomically written and include model/optimizer state, tokenizer and manifest hashes, validation history and batch-generator state.
- Resume refuses mismatched architecture, tokenizer or manifest fingerprints.
- The final report records actually consumed training tokens, source/split counts, precision, throughput and held-out test loss.

## Current limitations

This first implementation is single-node and keeps tokenized document chunks in memory. It does not implement distributed data parallelism, FSDP, tensor/pipeline parallelism, activation offload, streaming tokenization, packing across document boundaries, curriculum scheduling, multimodal batches, or automated checkpoint promotion. Hardware-specific throughput must be measured before scale-up. No training is launched by adding this code.
