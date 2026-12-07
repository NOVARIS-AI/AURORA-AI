# AURORA unified foundation-model research blueprint

**Status:** Stage 1 research specification, not a claim of trained capability.  
**Target:** an independently trained, unified multimodal foundation model.

## 1. Research objective

AURORA is an independent foundation-model research project. Its target is one coherent learned model family spanning language, knowledge, reasoning, mathematics, code, perception, audio, video, spatial and structured scientific information. It is not a wrapper around commercial model APIs.

"Unified" means modality-specific encoders and decoders may remain specialized, while learned representations are integrated through a shared trainable backbone and evaluated for cross-modal transfer. It does not require raw pixels, waveforms, text and coordinates to use an identical tokenizer.

No public source reveals the complete private architecture or training recipe of unreleased frontier models. AURORA must use public research, reproducible experiments and its own measured results. It must not claim equivalence to GPT-7 or any other model without independent evidence.

## 2. Architecture baseline and hypotheses

### Current baseline

The current scalable text baseline is a dense decoder-only Transformer with byte-v1 tokenization, learned positional embeddings, PyTorch TransformerEncoderLayer blocks, GELU feed-forward layers, tied token embeddings and optional activation checkpointing. The 70M configuration instantiates 70,405,120 parameters. It is randomly initialized until a valid training run updates its weights.

This baseline is valuable because it is executable and auditable. It is not the proposed final architecture.

### Candidate architecture family

| Candidate | Research question | Adoption condition |
|---|---|---|
| Dense decoder-only Transformer | Establish a reproducible quality/throughput baseline | Baseline tests and matched training run |
| RMSNorm + RoPE + GQA + SwiGLU | Improve stability, attention efficiency and parameter use | Experimental 67.1M candidate implemented; training and matched evaluation still required |
| Local/global attention | Improve long-context efficiency | Better long-context quality and memory with no unacceptable regression |
| Multi-token prediction | Improve representation or training efficiency | Controlled held-out gain |
| Mixture-of-Experts | Increase capacity per active FLOP | Quality/latency/cost benefit after distributed-system overhead |
| Shared multimodal backbone | Learn transferable representations across modalities | Cross-modal gains, not only isolated modality performance |

Do not add several architectural changes in one experiment. Use ablations to identify which change caused a result.

### Multimodal target

- Shared backbone for joint learned representations.
- Specialized modality encoders for vision, audio, video, spatial and structured data.
- Typed segments preserving timestamps, boundaries, units, coordinates and modality identity.
- Task-specific output heads/decoders where output distributions differ.
- Shared training objectives and cross-modal alignment where pairing and rights permit.

Existing multimodal code is scaffolding. It is not evidence of end-to-end modality capability or completed multimodal training.

## 3. Tokenizer research

Keep byte-v1 as the compatibility baseline. Evaluate SentencePiece Unigram and BPE candidates with byte fallback and identity normalization. Initial vocabulary experiments: 16K, 32K and 64K.

Evaluate the same held-out sample set across languages and scripts. Record UTF-8 bytes, Unicode characters, token count, bytes/token, tokens/1,000 characters and exact round-trip rate. Include code, mathematical notation, rare words, diacritics, combining marks, right-to-left scripts, CJK and low-resource language samples.

A tokenizer's aggregate compression score must not hide language-specific regressions. Report per-language results and script coverage. Keep evaluation material out of tokenizer training when it is intended as a held-out benchmark.

A tokenizer change is not approved by this benchmark alone. It requires a versioned vocabulary/model artifact, tokenizer tests, corpus retokenization, dataset manifest migration, checkpoint incompatibility documentation and matched model training comparisons. The current 70M byte-v1 model must remain loadable.

## 4. Data foundation

The Knowledge Ocean is a discovery and preservation system, not automatically a training corpus. Separate discovered metadata, acquired content, parsed text, deduplicated candidates, privacy/safety-reviewed material, rights-cleared material, exact-hash training manifests, and actual training tokens consumed.

Include formal, non-formal, informal, experiential, apprenticeship, community-transmitted, research and self-directed knowledge. Do not equate certification status with truth or value. Preserve source, language, explicitly supplied region, version, attribution, retrieval time, content hash, permission evidence, uncertainty and quality labels.

Do not infer worldwide coverage from a publisher's headquarters or a source catalogue. Measure actual corpus coverage from explicit content metadata. Keep metadata-only records out of text-token totals. Do not silently flatten mixed or incompatible licences into blanket permission. Public availability is not training permission. ChatGPT-generated material must not be used as competing-model training data.

### Data mixture

Use a measured, adaptive mixture rather than fixed permanent percentages. Track unique bytes/tokens, source diversity, language/script distribution, domain distribution, duplicate rate, document length, quality, rights status and capability gaps. Sampling changes must be versioned and reproducible.

## 5. Training methodology

1. Tokenizer and data qualification.
2. Causal next-token pretraining.
3. Continued pretraining on qualified domain/language gaps.
4. Capability-focused learning for code, mathematics and science.
5. Supervised instruction post-training.
6. Preference/outcome optimization using reliable comparisons and verifiable outcomes.
7. Multimodal alignment and modality-specific objectives.
8. Continual evaluation and controlled model updates.

Use fixed seeds, versioned configs/manifests, source-isolated train/validation/test splits, atomic checkpoints, optimizer-state recovery, finite-loss/gradient guards, held-out validation and no automatic checkpoint promotion. Report training tokens actually consumed rather than planned tokens.

Reasoning examples should include verifiable tasks, not just polished final answers. Avoid rewarding verbosity or unsupported certainty. Separate correctness, explanation quality, calibration and task success.

## 6. Compute estimation

For a dense decoder-only model, use the first-order estimate:

training FLOPs approximately 6 × parameter count × training tokens.

This is a planning approximation, not a hardware benchmark. It does not capture all attention, optimizer, data pipeline, communication, checkpointing, evaluation or multimodal overhead.

The included estimator reports this approximation, parameter storage and a rough AdamW state estimate. Hardware time is explicitly idealized using peak TFLOPs multiplied by assumed utilization. Replace it with measured tokens/second and end-to-end wall time when hardware is available.

Scale in measured steps: existing 70.4M engineering baseline, then an approximately 350M experiment, then approximately 1B, then larger experiments only when qualified data, stable training, evaluation gains and compute are available. These are not launch promises or guaranteed optimal sizes.

## 7. Evaluation programme

Maintain public and private held-out suites for language modeling, multilingual quality by language/script, factual accuracy and calibrated uncertainty, mathematics and formal reasoning, code correctness under restricted execution, scientific understanding and evidence use, long-context retrieval and reasoning, vision/audio/video/spatial tasks, cross-modal transfer, robustness, safety, instruction following, latency, memory, throughput and cost.

Prevent train/test contamination at source, document and entity levels where possible. Record dataset versions, hashes, split rules, metric definitions, random seeds and evaluation code. Report aggregate and per-domain results, confidence intervals where appropriate, regressions and failure cases. A benchmark score is not a complete measure of intelligence.

## 8. Stage gates

| Gate | Required evidence |
|---|---|
| Architecture baseline | Reproducible model audit, forward/backward tests and benchmark harness |
| Tokenizer candidate | Per-language benchmark and reversible encoding tests |
| Corpus readiness | Unique actual text volume, source/language diversity, rights/privacy/safety and exact-hash receipts |
| 70M pretraining | Sustained run, consumed-token count, validation curves and resumable checkpoint |
| Scale-up | Matched evaluation improvement and measured compute feasibility |
| Reasoning improvement | Held-out, contamination-controlled task gains |
| Multimodal integration | End-to-end data path, trained encoders/projectors, objective and independent evaluation |
| Model promotion | No critical regressions, reproducible checkpoint and complete experiment record |

## 9. First implementation milestone

Stage 1 creates this research blueprint, a versioned architecture and tokenizer hypothesis configuration, an experimental RMSNorm/RoPE/GQA/SwiGLU model candidate, an optional rights-gated SentencePiece tokenizer benchmark/training utility, a first-order compute estimator, and a single-node rights-gated training runtime with validation and resumable checkpoints.

It does not replace byte-v1, alter the 70M model architecture, approve training data, launch training, or claim capability improvement. Those require subsequent controlled experiments.
