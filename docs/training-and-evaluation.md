# Training, Validation, and Experiment Records

AURORA records the dataset hash, provenance fields, model configuration, seed, source revision when available, device, timing, and loss history for each training run.

## Run a training experiment

```bash
python scripts/train.py \
  --config configs/tiny.json \
  --data path/to/permitted_corpus.txt \
  --data-source "Dataset name and source URL" \
  --data-license "Exact licence identifier" \
  --data-permission "Why this use is permitted" \
  --steps 1000
```

The JSON config is validated strictly; unknown keys are rejected, and command-line flags override config values. If provenance fields are omitted, the run can still be used for local engineering experiments, but it is marked incomplete. Do not publish it as a rights-cleared training result until the dataset source, licence, and permission are verified.

Outputs:
- `checkpoints/aurora-0.1.pt`: model weights and metadata (local artifact; do not commit to Git).
- `experiments/latest.json`: experiment manifest and loss history (review it before publishing).

The corpus is not copied into the repository. Never upload private, restricted, or unlicensed datasets.

## Evaluate on an independent corpus

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/aurora-0.1.pt \
  --data path/to/held_out_corpus.txt
```

The evaluator uses sliding windows: the first block_size bytes provide warm-up context, and every later next-byte target is scored exactly once using its full preceding context window. Batches are processed deterministically. It rejects an evaluation file whose SHA-256 exactly matches the training corpus hash stored in the checkpoint. This exact-file check does not detect partial overlap; dataset provenance and split discipline remain necessary.

The reported metrics are byte-level cross-entropy (nats per byte) and byte-level perplexity. They are useful for comparing compatible models on the same evaluation data, but are not complete measures of intelligence, reasoning, factuality, or usefulness.

## Reproducibility checklist

- Keep the source revision, seed, model configuration, and data hash.
- Preserve a held-out corpus that is never used for training, prompt selection, or tuning.
- Compare runs only when tokenisation and evaluation data are identical.
- Record runtime and device; free cloud hardware can vary.
- Document dataset source, exact licence, and permission.
- Never upload private, restricted, or unlicensed datasets.


## Foundation readiness smoke test

Run the automated tiny end-to-end test suite:

```bash
pytest -q
```

The smoke test creates a temporary synthetic corpus, trains a tiny model for only two steps, reloads the checkpoint with safe `weights_only=True` loading, runs a forward pass and generation, and checks the experiment manifest. This verifies wiring and checkpoint integrity; it is **not** meaningful pretraining, a capability result, or evidence that the model has learned useful language behaviour.

The reproducibility test checks that a fixed seed reproduces initial model weights and sampled training batches in the tested CPU environment. Full training runs can still vary across hardware, PyTorch versions, CUDA kernels, and nondeterministic operations. Record the environment and do not claim cross-platform bitwise reproducibility.

## Conversation-level leakage checks for chat fine-tuning

Before supervised chat fine-tuning, AURORA now fingerprints complete conversation records after canonicalising message roles and trimming surrounding content whitespace. The fine-tuning command rejects any exact conversation fingerprint present in both the training and validation JSONL files, even when the two files contain other different records.

This closes a gap left by comparing only whole-file hashes. It is still an exact-record check: it does not detect paraphrases, partial message reuse, templated near-duplicates, or semantic leakage. Curate splits at the conversation/source level, deduplicate the broader corpus, and keep a separate final test set that is not used for training or tuning.

The fine-tuning experiment records the number of unique conversations in each split and the result of the exact overlap check.

## Tokenizer decision

The byte tokenizer remains the current baseline. See [Tokenizer Research](tokenizer-research.md) for the controlled byte-versus-subword comparison protocol. No subword dependency or vocabulary change should be introduced until compression, multilingual coverage, training cost, and downstream quality are measured on documented corpora.


## Dataset intake audit

Before a first training run, inspect the corpus and create a machine-readable audit record:

```bash
python scripts/audit_dataset.py \
  --data path/to/corpus.txt \
  --source "Dataset publisher and source URL" \
  --license "Exact licence identifier" \
  --permission "Documented basis for this intended training use" \
  --output experiments/corpus-audit.json \
  --require-complete-provenance
```

The audit verifies strict UTF-8 decoding, records a SHA-256 hash and basic corpus counts, and counts exact duplicate non-empty lines after trimming surrounding whitespace. It does not modify the corpus. The strict flag fails when any provenance field is missing.

**Important:** complete fields are claims to document, not proof of legal permission. The report always marks rights review as requiring human review. Check the original licence, dataset terms, website access rules, privacy implications, and whether model training is an allowed use before treating a corpus as cleared. The duplicate counter is not semantic deduplication and does not detect paraphrases or partial overlap.


For a real training run, add `--require-complete-provenance` to make the trainer stop before creating a checkpoint if any of the three provenance fields are missing:

```bash
python scripts/train.py \
  --data path/to/reviewed-corpus.txt \
  --data-source "Dataset publisher and source URL" \
  --data-license "Exact licence identifier" \
  --data-permission "Documented basis for this intended use" \
  --require-complete-provenance
```

The trainer now embeds the dataset audit in both checkpoint metadata and the experiment record. This gate checks that the fields are present; it does not determine whether the claims are true or whether the licence permits model training. A person must review the original terms. Synthetic smoke tests can omit the strict flag because they are test fixtures, not real training runs.
