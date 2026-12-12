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
