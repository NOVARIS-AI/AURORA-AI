# Provider-assisted verification

AURORA has no human review team. This subsystem therefore supports structured
assessments from multiple external AI providers while keeping the evidence trail
and uncertainty visible.

## Current implementation

The first version is deliberately provider-neutral:

- accepts one JSON object per line from a provider review export;
- validates claim IDs, provider identities, verdict labels and evidence metadata;
- compares assessments for the same claim;
- preserves disagreement rather than forcing consensus;
- records evidence source IDs and basic publisher/date/source-type fields;
- labels every result `unverified`, leaves training eligibility ungranted, and
  does not infer source independence.

Run it with:

```bash
python scripts/compare_provider_reviews.py \
  --input data/provider-reviews.jsonl \
  --output knowledge/provider-review.json \
  --minimum-providers 2
```

Each input line has this shape:

```json
{
  "claim_id": "claim-001",
  "provider": "Provider A",
  "provider_model": "model identifier",
  "verdict": "supports",
  "rationale": "Explain the evidence and limitations.",
  "evidence": [
    {
      "source_id": "source-123",
      "title": "Source title",
      "publisher": "Publisher",
      "published_at": "2025-02-10",
      "source_type": "primary",
      "url": "https://example.org/source",
      "supports_claim": true
    }
  ]
}
```

Allowed verdicts are `supports`, `refutes`, `mixed`, and `insufficient`.
Allowed source types are `primary`, `secondary`, `tertiary`, and `unknown`.
The source type is supplied metadata, not a verified classification.

## Provider connection architecture

Real provider adapters should implement the same review contract. Each adapter
must receive a bounded claim plus the same evidence packet, return structured
JSON, identify its provider/model, and attach source references for every
material factual assertion. Adapters must not be allowed to silently write to
the Knowledge Reservoir or training datasets.

Provider calls are not implemented in this version. No API keys, accounts,
network access, or paid services are required to run the local comparison and
tests. This keeps provider choice replaceable and avoids coupling AURORA to one
vendor.

## Review policy

1. Ask providers to assess the claim independently before showing them one
   another's conclusions.
2. Ask each provider to search for counter-evidence, not only confirmation.
3. Prefer traceable primary sources where appropriate; record publication
   dates and publisher identity.
4. Compare the underlying sources, not just provider verdicts.
5. Treat two providers citing the same article as one evidence trail, not two
   independent confirmations.
6. Preserve unresolved disagreement and route high-impact claims to a
   cautious/unknown state.
7. Keep provider outputs separate from model training until a later, separately
   tested data-eligibility process exists.

Provider models may share training data, retrieval systems, sources, or biases.
Different provider names do not guarantee independent judgement. Even unanimous
agreement is only provisional. This engine does not browse, fact-check source
contents, calculate truth probabilities, or prove claims true or false.
