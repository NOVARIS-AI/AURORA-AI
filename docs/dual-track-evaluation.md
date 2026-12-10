# Dual-track evaluation

Build the evaluation set before the first long run, so every later change is judged against the same fixed measures. Nothing here runs a model: generation happens in the Kaggle notebooks, and the scripts below read the files those notebooks save.

## Practical Track: adapter versus its own base model

Question: did fine-tuning help, and did it break anything else?

### Task file

`eval_tasks.jsonl` lives in the private practical dataset repository, next to `train.jsonl`. One JSON object per line:

```json
{"task_id": "t-001", "category": "targeted", "prompt": "…", "reference": ["accepted answer", "another accepted answer"], "match": "exact"}
```

| Field | Meaning |
| --- | --- |
| `task_id` | Unique non-empty string |
| `category` | `targeted` for what the fine-tune should improve; `general` to check other abilities did not get worse |
| `prompt` | The user message given to the model |
| `reference` | An accepted answer, or a list of accepted answers |
| `match` | `exact` (default) or `contains`, after normalisation |

Normalisation removes `<think>…</think>` blocks, folds case and character width, collapses whitespace and trims punctuation at the edges. Use `exact` for short factual answers and `contains` when the answer sits inside a sentence.

Evaluation prompts must never be training data. The notebook stops if any evaluation prompt matches a message in `train.jsonl`. Keep the task set fixed across runs; changing it means earlier results cannot be compared.

### Producing and comparing predictions

The notebook writes two files per base into `adapters/<base_id>/` of the private model repository:

- `predictions-<base_id>-base.jsonl`: the base model with the adapter switched off
- `predictions-<base_id>-tuned.jsonl`: the same model with the adapter on

Each row is `{"task_id": "…", "output": "…"}`. Download both, then run:

```bash
python scripts/compare_practical_models.py \
  --tasks eval_tasks.jsonl \
  --base-predictions predictions-qwen3-4b-base.jsonl \
  --tuned-predictions predictions-qwen3-4b-tuned.jsonl \
  --output reports/practical-model-comparison-qwen3-4b.json
```

To choose between bases, run it once per base on the same task file and compare the reports.

### Reading the report

For each category the report gives correct counts, accuracy, the task IDs gained and lost by fine-tuning, a sign-test p-value and a verdict:

| Verdict | Meaning |
| --- | --- |
| `too_few_tasks` | Fewer than 30 tasks in the category; no claim is made |
| `tuned_better` / `base_better` | At least 30 tasks, a two-sided exact sign test on the paired disagreements gives p < 0.05, and one side clearly wins |
| `no_clear_difference` | At least 30 tasks, but the difference could be chance |

`general_accuracy_dropped` is true when the tuned model answers fewer general tasks correctly than its base. A missing prediction counts as wrong and is reported. Results come from one run per model; seed-to-seed variation is not measured.

## Foundation Track: byte-v1 baseline versus the modern candidate

Question: is the modern 67.1M candidate better than the byte-v1 baseline?

### Why bits per byte

The byte-v1 model predicts one byte per token. The modern candidate uses a 32,000-token SentencePiece vocabulary, so one token covers several bytes. Mean loss per token is therefore not comparable between them: the subword model can show a higher per-token loss while compressing the same text better. Both runs are converted to bits per byte of the same held-out text:

```
bits per byte = (mean loss in nats × scored tokens) / (ln 2 × scored bytes)
```

### Matching the runs

A byte model and a subword model cannot match on both data and compute, because they turn the same text into different numbers of tokens. Choose one before running; the config default is `compute`:

- `compute`: estimated training FLOPs (6 × parameters × tokens processed) within the tolerance, default 10%
- `data`: training bytes processed within the tolerance

The comparison is marked invalid, and names no winner, when the runs are not matched or were not scored on the same held-out text (`scored_bytes` must be equal).

### Run reports and command

Each run supplies one JSON report:

| Field | Meaning |
| --- | --- |
| `label`, `tokenizer` | Names for the record |
| `parameters` | Trainable parameter count |
| `mean_loss_nats` | Mean held-out cross-entropy per token, in nats |
| `scored_tokens`, `scored_bytes` | Tokens scored, and the UTF-8 bytes of held-out text they cover |
| `train_tokens_processed`, `train_bytes_processed` | Training tokens processed, and the UTF-8 bytes of training text they cover |

```bash
python scripts/compare_foundation_runs.py \
  --run-a reports/run-byte-v1.json \
  --run-b reports/run-modern.json \
  --matched-on compute \
  --output reports/foundation-run-comparison.json
```

### Not yet automated

The current trainers report `final_test_loss` but not `scored_tokens`, `scored_bytes` or `train_bytes_processed`. Until their reports include those fields, build the two run reports by hand from the corpus and tokenizer. This comparison has not been run on real data.

For a first sanity check that a single model learned anything, the existing research engine (`scripts/research.py`) compares a checkpoint with uniform and training-unigram baselines.
