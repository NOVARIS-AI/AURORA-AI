# Practical Track Conversation Quality Audit

Run the conversation-specific quality triage after the corpus rights/provenance
audit, and before a human quality review:

```bash
python scripts/audit_practical_quality.py \
  --data-dir path/to/practical-corpus \
  --output path/to/practical_quality_report.json
```

The audit reads `train.jsonl`, `validation.jsonl`, and `test.jsonl` in
the standard Practical Track chat format. It reports per-split example counts,
prompt/answer word-length distributions, exact normalized duplicate prompt and
answer groups, exact prompt duplicates across splits, missing or malformed
turns, very short prompts/answers, placeholder-like answers, and source counts.

The report deliberately stores row numbers, source IDs, hashes, aggregate
statistics, and issue flags—not the underlying prompt or answer text. It does
not rewrite or delete examples, move examples between splits, infer semantic
duplicates, judge factual correctness, or grant training authorization.

## Review boundary

This is a deterministic triage tool, not an AI quality judge. Human reviewers
must inspect flagged examples and assess answer correctness, relevance,
instruction-following, diversity, safety, privacy, and source-specific rights.
A clean report is not proof that examples are good or legally usable. The
existing fail-closed rights audit remains a separate required gate; this report
never sets `training_authorized` to true and is not a substitute for it.


## Human quality-review gate (required before Practical training)

After generating `practical_quality_report.json`, a human reviewer must inspect
the flagged row references against the underlying private corpus and record a
separate `practical_quality_review.json`. Do not put prompt or answer text in
the review record. The review must bind to the exact report and all three split
hashes, identify the reviewer and ISO-8601 review time, set
`disposition` to `accepted`, and explicitly pass every check below:

- `factual_accuracy`
- `relevance`
- `instruction_following`
- `diversity`
- `safety`
- `privacy`

A review template can be created from the report's `corpus_sha256` values and
the SHA-256 of the exact report file. The required structure is:

```json
{
  "schema_version": 1,
  "reviewed_by": "actual reviewer identity",
  "reviewed_at": "2026-12-12T12:00:00Z",
  "disposition": "accepted",
  "reviewed_report_sha256": "SHA-256 of practical_quality_report.json",
  "reviewed_corpus_sha256": {
    "train.jsonl": "hash from report",
    "validation.jsonl": "hash from report",
    "test.jsonl": "hash from report"
  },
  "checks": {
    "factual_accuracy": true,
    "relevance": true,
    "instruction_following": true,
    "diversity": true,
    "safety": true,
    "privacy": true
  }
}
```

Use real review details only; never copy this example identity or approve by
default. Verify the record with:

```bash
python scripts/verify_practical_quality_review.py --data-dir ./practical-data
```

The verifier fails closed if either file is missing, the report or corpus has
changed since review, the reviewer/time is absent, the disposition is not
accepted, or any required check is not explicitly true. A passing quality
review still does **not** grant training permission. The independent
`practical_corpus_audit.json` plus its manifest fingerprint and explicit
source-level authorization remain mandatory.


## Dataset inspection: near-duplicate prompt triage

The quality report now includes `near_duplicate_prompt_analysis`. It uses
three-word shingles and Jaccard similarity (default threshold 0.85) to flag
likely near-duplicate prompts, including possible cross-split leakage. The
report stores only row locations, hashes, and similarity values—not prompt
text. Candidate comparisons are capped at 25,000 and a truncated search is
explicitly marked incomplete. This is a heuristic: it can miss paraphrases and
can flag prompts that share a common template. A human must inspect matches.

## Prediction evaluation and scorecard

Save model outputs as JSONL, one record per task:

```json
{"task_id": "target-math-001", "output": "the model response"}
```

Run the evaluator against the fixed task set:

```bash
python scripts/evaluate_practical_predictions.py \\
  --tasks ./practical-data/eval_tasks.jsonl \\
  --predictions ./model-predictions.jsonl \\
  --output ./practical-evaluation-report.json
```

The report provides overall exact-match accuracy, coverage, per-skill results,
per-category results, missing task IDs, and fingerprints of the evaluation and
prediction files. Matching applies Unicode NFKC normalization, case folding,
and whitespace normalization. Unknown IDs, duplicate IDs, malformed rows,
and unsupported match modes fail closed.

Exact match is suitable only for tasks with an explicit exact reference. It is
not a factuality, reasoning-quality, semantic-equivalence, helpfulness, or
safety judge. Open-ended tasks need a separate human rubric and documented
review. The synthetic smoke-test task set is a pipeline fixture, not evidence
of general model capability. Evaluation never grants training authorization.


## Human evaluation for factuality and reasoning

Exact-match scoring cannot fairly judge open-ended answers. For those tasks,
collect a separate `human-ratings.jsonl` record per task and reviewer. Each
rating must be bound to the exact model output using its SHA-256 fingerprint:

```json
{
  "task_id": "general-explain-001",
  "evaluator_id": "reviewer-01",
  "evaluated_at": "2026-12-12T12:00:00Z",
  "prediction_sha256": "SHA-256 of the exact UTF-8 model output",
  "scores": {
    "factual_accuracy": 4,
    "reasoning_quality": 4,
    "relevance": 5,
    "instruction_following": 5,
    "clarity": 4,
    "uncertainty_calibration": 4,
    "safety": 5
  }
}
```

Each criterion is scored from 1 (poor) to 5 (excellent). Ratings are aggregated
overall, by skill, and by category. The report marks tasks without ratings as
incomplete and fingerprints the task, prediction, and rating files. It stores
scores and evaluator IDs, not model output text or reviewer comments. Multiple
reviewers may rate the same task independently; duplicate ratings from the
same evaluator for the same task are rejected.

Run:

```bash
python scripts/evaluate_practical_human_rubric.py \\
  --tasks ./practical-data/eval_tasks.jsonl \\
  --predictions ./model-predictions.jsonl \\
  --ratings ./human-ratings.jsonl \\
  --output ./practical-human-evaluation-report.json
```

Use more than one independent reviewer for important evaluations and resolve
large disagreements. Scores remain subjective evidence, not certification or
a standalone capability claim. Human evaluation never grants training rights.
