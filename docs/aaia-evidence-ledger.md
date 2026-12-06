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

For learning, AAIA should store claim status as metadata. Contested, uncertain, false, outdated and unsupported observations can remain available as attributed observations for analysis, but must not be represented as established facts. If the system cannot verify a claim, it must say so. The claim verifier is deliberately conservative and does not require a human review queue. Automated evidence routing is a confidence signal, not a guarantee of truth; independent evaluation remains necessary.


## Autonomous evidence routing

The normal Knowledge Ocean pipeline does not wait for human reviewers. It assigns evidence-strength buckets automatically:

| Evidence result | Knowledge bucket |
|---|---|
| Multiple independent sources, including a declared primary source, refute the claim | `bad_information_candidate` |
| Multiple independent sources support the claim | `supported_information_candidate` |
| Evidence supports and refutes the claim | `disputed_information` |
| Limited evidence against the claim | `suspicious_unverified_information` |
| Limited evidence for the claim | `weakly_supported_information` |
| No direct evidence | `unverified_information` |

These are not absolute truth labels. In particular, no evidence does not mean false. A bad-information candidate can be deprioritised or excluded from factual-answer retrieval while remaining stored as an attributed example of a false or challenged claim. Disputed material retains both sides and their sources.

The current claim engine compares evidence records supplied to it. It does **not yet fetch sources, authenticate publisher identities, discover claims, or infer support/refutation from page contents**. Those are the next automation components; the current status must not be mistaken for an end-to-end autonomous fact-checker. No human approval is required, but training still has separate automated rights, privacy, safety, quality and evaluation gates.
