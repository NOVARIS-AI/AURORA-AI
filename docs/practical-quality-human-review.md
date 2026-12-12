# Practical Track human quality review gate

Run the quality triage on the exact corpus package:

```bash
python scripts/audit_practical_quality.py --data-dir ./practical-data
```

The report includes SHA-256 fingerprints for train, validation and test splits.
A reviewer must inspect flagged rows in the private corpus and assess answer
correctness, relevance/instruction-following, diversity/representativeness,
safety, privacy, and source/rights context. The report intentionally contains
row references and flags rather than prompt/answer text.

Create `practical_quality_review.json` beside the reports using this shape:

```json
{
  "schema_version": 1,
  "reviewed_by": "reviewer identity",
  "reviewed_at": "2026-12-12T12:00:00+01:00",
  "quality_report_sha256": "SHA256 of practical_quality_report.json",
  "corpus_sha256": {
    "train.jsonl": "SHA256 from the quality report",
    "validation.jsonl": "SHA256 from the quality report",
    "test.jsonl": "SHA256 from the quality report"
  },
  "disposition": "accepted",
  "checks": {
    "answer_correctness": true,
    "relevance_and_instruction_following": true,
    "diversity_and_representativeness": true,
    "safety": true,
    "privacy": true,
    "source_and_rights_context": true
  },
  "review_notes": "Summarize what was inspected and how flagged rows were handled."
}
```

Only use `accepted` after the review is genuinely complete. Use
`needs_changes` when it is not; that blocks the gate. Do not mark a check true
without doing it. Keep the review record private because reviewer identity and
notes may be sensitive.

Validate the exact files:

```bash
python scripts/audit_practical_quality_review.py \
  --data-dir ./practical-data \
  --report ./practical-data/practical_quality_report.json \
  --review ./practical-data/practical_quality_review.json
```

The validator fails closed if the report or review is absent, stale, bound to
different split hashes, missing required checks, lacks a timezone-aware review
timestamp, or is not explicitly accepted. Re-run the quality audit and repeat
the review whenever any split changes.

## Separate authorization boundaries

This gate is quality review only. It never sets `training_authorized` true.
The existing source rights/provenance audit must independently pass, every
source must remain explicitly reviewed and training-authorized, and the
manifest's rights-audit fingerprint must still match. The notebook requires
both gates before training. Neither gate starts training, uploads data, or
changes model weights.
