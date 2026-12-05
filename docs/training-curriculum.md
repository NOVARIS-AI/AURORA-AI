# AURORA staged training curriculum (v1)

## Purpose and status

This is the training plan for AURORA's independent model. It adapts common foundation-model practice to this project's actual constraints: a small randomly initialised byte-level Transformer, a phone-first workflow, an optional older laptop, and a near-zero budget.

This is a staged research plan, not a claim that frontier-scale training is feasible on the current hardware. The existing code implements a small text-only next-byte baseline and supervised conversational fine-tuning. It does not yet implement multimodal training, distributed training, preference optimisation, or reinforcement learning.

## Training stages

### Stage 0 — data and experiment readiness

- Inventory every candidate dataset and its exact source, version, licence, permission basis, intended use, language, modality, and SHA-256.
- Separate train, validation, and final test sources before training. Keep the final test set untouched.
- Run the dataset audit, registry, and first-training preflight.
- Use AI providers to assist with quality analysis, language/topic classification, duplicate discovery, and evidence review. Treat these as fallible signals, not legal permission or ground truth.
- Do not ingest a source into training merely because it is publicly downloadable.

Exit criteria: data provenance is documented, intended training use is permitted, train/validation/test splits are disjoint at source/document level as far as practical, and the training preflight passes.

### Stage 1 — foundation pretraining

Objective: causal next-token prediction on text. AURORA currently uses UTF-8 bytes, so the current objective is next-byte prediction.

Begin with a tiny reproducible experiment to validate the pipeline. Then compare larger configurations only when data and compute allow. Record data hashes, model config, tokenizer version, seed, steps, tokens processed, device, runtime, training loss, validation loss, and held-out results.

Do not mistake lower training loss for general intelligence. Watch the train/validation gap and evaluate on independent text.

### Stage 2 — curriculum expansion and domain balance

Expand data deliberately rather than maximising raw volume. Potential text categories:
- general prose and educational explanations;
- mathematics and structured problem-solving;
- programming language and code explanations;
- science and technical material;
- multilingual and regional-language material;
- carefully licensed reference and public-domain works.

Keep source-level mixture weights explicit. Evaluate each category separately so a large web corpus does not drown out smaller but important categories. Do not assume a dataset advertised as large is balanced, clean, or suitable for every task.

### Stage 3 — supervised instruction and conversation fine-tuning

Use curated JSONL conversations with alternating user/assistant turns. The current fine-tuning implementation masks user text from the loss and trains on assistant response bytes.

Build examples for instruction following, explanations, summarisation, question answering with evidence, uncertainty, refusals, and tool-use demonstrations. Provider-generated examples are synthetic: validate them against trusted references or deterministic checks, deduplicate them, label their origin, and keep a held-out evaluation set.

### Stage 4 — tool-use and research behaviour

First build safe software tools and deterministic task environments. Then collect demonstrations and outcomes for search, document parsing, source comparison, and structured knowledge retrieval.

Measure two systems separately:
1. raw AURORA model performance without tools;
2. AURORA plus retrieval/tools performance.

A retrieval system supplying facts is not evidence that those facts are stored in model weights. Tool use must be taught through examples and evaluated on unseen tasks.

### Stage 5 — preference and outcome optimisation (future)

Only after a stable supervised model and reliable evaluations exist, investigate preference optimisation or reinforcement learning.

Possible feedback sources:
- human preference comparisons for qualities that are subjective;
- deterministic verifiers for objectively checkable tasks such as exact calculations or tests;
- AI-provider critiques as weak, fallible auxiliary signals.

Do not treat multiple AI votes as independent truth. Prevent reward hacking with held-out adversarial tests, source provenance, disagreement tracking, and regression suites. This stage is not implemented.

### Stage 6 — multimodal research (future)

Text remains the first target. Image, audio, and video require suitable encoders/tokenizers, aligned paired data, modality-specific objectives, and substantially more compute. Do not simply append raw image/audio bytes to the current text tokenizer and call it multimodal understanding.

Prototype one modality at a time, with its own data governance and evaluation. This stage is not implemented.

### Stage 7 — continuous evaluation and controlled releases

Every training stage must have:
- a fixed held-out test set;
- capability-specific evaluations, not just loss;
- data and checkpoint lineage;
- safety and privacy checks;
- comparisons against the previous checkpoint;
- rollback when regressions appear.

Never promote a checkpoint solely because its training loss decreased.

## What we should do first

1. Complete the data-source and rights review for a small, suitable text corpus.
2. Prepare an initial train/validation/test split with source-level separation.
3. Run the preflight command documented in [First Training Readiness Gate](first-training-readiness.md).
4. Run a small baseline pretraining experiment and record its actual results.
5. Only then expand data volume, model size, and training stages.

The first successful run is an engineering baseline, not a frontier model. The project's progress is measured by reproducible improvements on held-out evaluations.
