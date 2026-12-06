# AURORA configurable 70M architecture

## What was added

AURORA now has a separate configurable decoder-only text backbone in
`aurora/scalable_model.py`. The original small baseline remains intact for
backwards compatibility. The new configuration is `configs/model-70m.json`.

The initial shape is:

- 14 Transformer blocks
- hidden width 640
- 10 attention heads (64 dimensions per head)
- feed-forward width 2,560 (4x hidden width)
- 2,048 byte-token context
- 256-entry UTF-8 byte vocabulary
- tied input/output token embeddings
- optional activation checkpointing

The expected parameter count from this exact PyTorch module layout is
**70,405,120 trainable parameters**. The audit script instantiates the actual
model and counts parameters; it does not rely on a spreadsheet estimate.
The configured hard ceiling is 75,000,000 parameters.

Run the architecture audit:

```bash
python scripts/audit_scalable_model.py \
  --config configs/model-70m.json \
  --output runs/scalable-audit/scalable-model-report.json
```

The audit checks the actual parameter count, tied embeddings, configured
budget and a finite forward/loss pass. Its probe uses synthetic token IDs and
proves software integrity only. It does not establish language ability or
pretraining progress.

## Tokenizer and multimodal scope

This first 70M target deliberately keeps the existing byte tokenizer, so the
new model can use the repository's current token IDs without silently changing
data semantics. A byte is one token here; therefore a 2,048-token context is
not comparable to 2,048 subword tokens in Pythia or another model.

This is the text backbone only. It does not magically make images, audio,
speech, video, music or spatial data trainable by this model. Existing
multimodal encoders and experiment code remain separate research components;
a later integration must define modality-specific objectives, data decoders,
and independent benchmarks before claiming end-to-end multimodal ability.

## Resource planning

The 70,405,120 FP32 parameters occupy 281,620,480 bytes (about 269 MiB) for
weights alone. Training requires more memory:

- FP32 weights: about 269 MiB
- FP32 gradients: about 269 MiB
- AdamW first and second moments: about 538 MiB combined
- Activations, attention workspaces, temporary buffers and data batches: extra,
  and often the largest variable cost

The theoretical minimum represented by weights, gradients and AdamW moments is
already around 1.05 GiB before runtime overhead. Do not use that number as a
VRAM sizing promise.

Recommended planning target: a CUDA GPU with **16 GB VRAM or more**, BF16
support, activation checkpointing, micro-batch size 1 initially, and gradient
accumulation. On 8–12 GB GPUs, reduce context to 1,024 or 512, retain
micro-batch 1, and benchmark peak memory before attempting a long run. A
32 GB system-RAM machine is a more comfortable development host. CPU-only
machines are suitable for unit tests, architecture audits and small debugging
runs, but full pretraining will be slow. A phone is not a realistic host for
training this model.

These are conservative engineering estimates, not measured hardware results.
The first actual training benchmark must record GPU model, VRAM, precision,
sequence length, micro-batch, accumulation, tokens/second, peak allocated
memory, wall time and checkpoint size.


## Hardware benchmark command

After the audit, measure runtime on the machine that will actually be used:

```bash
python scripts/benchmark_scalable_model.py \\
  --config configs/model-70m.json \\
  --device auto --mode inference \\
  --batch-size 1 --sequence-length 128 \\
  --warmup-steps 1 --steps 3 \\
  --output runs/scalable-audit/runtime-benchmark.json
```

For a short training-step memory/throughput check, change `--mode inference` to
`--mode training`. Start with a short sequence length. The training benchmark
uses synthetic random token IDs and updates only its temporary in-memory model;
it does not save or promote a checkpoint. CUDA peak allocated memory is reported
when CUDA is selected. CPU memory is not measured by this script. Benchmark
results should be recorded with the exact hardware, PyTorch version and config.

## Training scale and compute

The config's initial planning budget is 50 million byte tokens. A rough dense
Transformer training estimate is approximately 6 x parameter_count x
training_tokens FLOPs, or about 2.1e16 FLOPs for 50M byte tokens at this size.
This is a planning approximation, not a wall-clock prediction. The byte
tokenizer makes direct token-count comparisons with subword models invalid.

Fifty million byte tokens are an engineering-scale first phase, not a claim of
convergence or frontier-level quality. Scaling toward roughly 20 training
tokens per parameter would imply about 1.4 billion tokens, which is a much
larger compute and data-rights commitment. Do not launch that scale until
smaller runs show reliable held-out improvements and the resource budget is
known.

## Optimisation starting point

The versioned config records AdamW, peak learning rate 3e-4, weight decay 0.1,
betas (0.9, 0.95), 2,000 warmup steps, gradient clipping at 1.0,
micro-batch 1 and accumulation 32. These are initial hypotheses, not proven
optimal settings. Run controlled learning-rate and sequence-length sweeps on
small permitted data before committing to a long run.

## Benchmarks required before calling it capable

1. **Engineering integrity:** exact parameter count, finite logits/loss,
   tied embeddings, causal-mask leakage test, gradient finiteness and
   checkpoint reload.
2. **Training health:** train and validation loss curves, gradient norms,
   tokens/second, peak memory, skipped/failed steps and reproducible seed.
3. **Independent text quality:** bits-per-byte on a source-isolated held-out
   corpus, with the byte-tokenizer limitation stated. Never compare raw
   perplexity to models using different tokenizers.
4. **Capability probes:** separately held-out reading comprehension, factual
   retrieval, reasoning/math, code completion and instruction-following
   tests, with exact benchmark versions and contamination checks.
5. **Regression tests:** compare each candidate with the previous checkpoint
   on the same permitted test suites. Report per-domain results, not only one
   aggregate score.

A model must beat a simple baseline on held-out data and show repeatable
improvement across seeds before the result is treated as meaningful.

## Training safeguards

- Keep discovery samples out of training unless exact-sample rights,
  provenance, privacy, safety and quality gates pass.
- Verify exact file hashes and source-isolated train/validation/test splits
  immediately before training.
- The test split is evaluation-only and never participates in optimisation.
- The rights receipt checker validates evidence fields and hashes; it does
  **not** authenticate an issuer or independently decide legal permission.
  Missing or uncertain rights evidence must block training.
- Do not use ChatGPT-generated outputs or assessments as AURORA training data.
- Keep credentials out of the repository and do not upload raw unapproved data
  into public artifacts.
- Save atomic checkpoints, keep the best validation checkpoint, clip gradients,
  stop on non-finite loss/gradients and preserve the full run report.
- Do not automatically promote a checkpoint. Promotion requires separate
  benchmark review and a rollback-capable versioned release.
- A successful synthetic CI smoke test is not a real training run.

## Current status

The architecture, config, parameter-budget guard, audit CLI and tests are
implemented. The foundation workflow now audits the 70M architecture. This
does **not** mean 70M training has started: no suitable rights-cleared corpus
or measured training hardware is currently established. The audit creates
randomly initialized weights in memory and reports their shape; it does not
produce a trained checkpoint.
