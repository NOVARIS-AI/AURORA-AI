# AURORA modern dense Transformer candidate

## Status

This is a second, experimental architecture alongside the existing 70.4M byte-v1 baseline. It is independently initialized and untrained. It does not replace existing checkpoints or establish a capability improvement.

## Implemented components

- RMSNorm with FP32 variance accumulation.
- Rotary positional embeddings (RoPE).
- Grouped-query causal attention using PyTorch scaled-dot-product attention.
- SwiGLU feed-forward layers.
- Pre-normalized residual blocks.
- Tied input/output token embeddings.
- Explicit configuration validation and parameter-count estimation.

The implementation is in aurora/modern_transformer.py. The candidate configuration is configs/model-modern-70m-research.json.

## Candidate scale

The configuration uses 32,000 vocabulary entries, width 512, 18 layers, 8 query heads, 2 key/value heads, 4,096 context positions and SwiGLU hidden width 1,408. Its analytically estimated parameter count is 67,127,808, below the configured 75M ceiling.

The tokenizer identifier is deliberately marked sentencepiece-candidate-untrained. No vocabulary has been trained or migrated. The architecture can be tested with small vocabularies, but this candidate is not ready for actual training until its tokenizer artifact and rights-cleared corpus are available.

## Required comparison

Compare this candidate with the existing byte-v1 baseline using:
- matched parameter and training-compute budgets;
- the same qualified data where tokenization permits a fair comparison;
- tokenizer-aware byte-normalized validation metrics;
- per-language and per-domain evaluation;
- throughput, peak memory and checkpoint size;
- short-context and long-context tests;
- training stability and reproducibility.

Do not attribute a gain to the architecture if tokenizer, data mixture, context length or compute also changed. Run ablations for RMSNorm, RoPE, GQA and SwiGLU before deciding which components to retain.

## Promotion gate

The candidate remains experimental until it has a versioned tokenizer, rights/privacy/safety-qualified data, a reproducible training run, independent evaluation and no unacceptable regressions. No automatic promotion or replacement of byte-v1 is allowed.


## Reproducible architecture audit

Run a CPU smoke audit of the full candidate configuration without training:

    python scripts/audit_modern_transformer.py --config configs/model-modern-70m-research.json --device cpu --output runs/modern-transformer/audit.json

The audit instantiates the configured model, compares actual and analytically estimated parameter counts, checks the configured parameter ceiling, and runs a finite two-token forward pass. It does not update weights. CPU memory requirements are higher than the 70M parameter storage alone; use a suitable environment.
