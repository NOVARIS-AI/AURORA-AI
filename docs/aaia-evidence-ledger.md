# AURORA Evidence Ledger and Claim Verification

## Why this exists

A source URL and SHA-256 establish provenance/integrity signals, not factual truth. The evidence ledger provides a repeatable way to organise claim-level evidence, compare support and refutation, preserve disagreement, and produce a human-review queue.

## Input format

Create a JSON file with a `claims` array. Each claim has a unique ID, one atomic claim statement, and evidence records:

```json
{
  "claims": [{
    "claim_id": "biology-cell-001",
    "claim": "A concise, independently checkable factual statement.",
    "evidence": [{
      "source_id": "textbook-chapter-4",
      "url": "https://publisher.example/chapter",
      "content_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "stance": "supports",
      "source_type": "primary",
      "publisher": "Publisher",
      "excerpt": "A short passage supporting the claim.",
      "independence_group": "publisher.example",
      "checked_at": "2026-12-06"
    }]
  }]
}
```

Allowed stances are `supports`, `refutes`, and `contextualises`. Source types are `primary`, `secondary`, `tertiary`, and `unknown`. The evidence excerpt, URL, publisher, source type, hash, and independence group are supplied by the researcher/reviewer; this tool does not fetch, authenticate, or prove them.

## Run

```bash
python scripts/verify_claim_evidence.py --input data/claims-for-review.json --output reports/claim-evidence.json
```

The report distinguishes:
- `corroborated_support` / `corroborated_refutation`: at least the configured number of independent direct-evidence groups, including at least one declared primary source.
- `contested`: independent evidence includes both support and refutation.
- `provisional_support` / `provisional_refutation`: direct evidence exists but the corroboration threshold is not met.
- `insufficient_evidence`: no direct support/refutation was supplied.

These are evidence states, **not truth labels**. Source types and independence groups need actual review. Multiple sites repeating one wire story are not independent. Multiple AI providers are not independent primary evidence. Time-sensitive claims need dates and current sources; scientific claims may require methods, replication and domain expertise; legal claims require jurisdiction and effective date.

## Relationship to AAIA and training

The ledger never auto-promotes a claim, changes weights, or grants training rights. Preserve the original observation and all counterevidence. A human reviewer must inspect the underlying source, context, methods, date, publisher, conflicts of interest and whether the evidence actually entails the claim. Separate factual confidence from copyright/licence, privacy, safety, quality and training-permission decisions.

For learning, AAIA should store claim status as metadata. Contested, uncertain, false, outdated and unsupported observations can remain available as attributed observations for analysis, but must not be represented as established facts. If the system cannot verify a claim, it must say so. The claim verifier is deliberately conservative and does not replace expert review or independent evaluation.


## Human review decisions and knowledge routing

A reviewer may attach a `human_review` object to a claim with four required fields: `decision`, `reviewer_id`, `reviewed_at`, and `rationale`. For example, a reviewer can record `decision: misleading` and explain the evidence that supports that judgement.

| Human decision | Knowledge bucket |
|---|---|
| `verified_true` | `verified_knowledge` |
| `verified_false`, `misleading`, `outdated` | `bad_information` |
| `contested` | `disputed_information` |
| `unsupported`, `needs_more_evidence` | `uncertain_information` |
| No review object | `pending_human_review` |

This prevents a lack of evidence from being mislabeled as false. False, misleading and outdated material is explicitly routed to the bad-information bucket, with the reviewer rationale preserved. Disputed claims retain both sides. Original observations are not erased; they remain attributed so AURORA can learn to recognise misinformation and explain why a claim was rejected.

The module records the reviewer ID and decision but does **not** authenticate the reviewer's identity or authority. A production review queue must enforce reviewer sign-in, role permissions, audit history, appeal/correction paths and reviewer quality checks. Human review does not itself grant copyright permission, privacy clearance or training eligibility. Training approval remains a separate AAIA gate.
