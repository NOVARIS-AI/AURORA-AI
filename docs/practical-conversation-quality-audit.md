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
