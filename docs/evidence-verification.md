# AURORA Evidence Review — first version

The Evidence Review stage takes a Knowledge River JSON bundle and finds other
source-linked passages that may be relevant to each extracted candidate claim.

Run:

```bash
python scripts/review_evidence.py \
  --bundle knowledge/river-bundle.json \
  --output knowledge/evidence-review.json
```

The initial implementation:
- checks the input bundle schema and source references;
- compares claim terms with other source segments;
- ranks possible evidence by claim-term coverage;
- flags a simple negation-marker mismatch as a possible conflict signal;
- records source IDs, dataset names, rights-review status and shared terms;
- preserves an explicit unverified status for every claim.

## Critical limitations

This is evidence retrieval, not factual verification. Lexical overlap can miss
paraphrases and can match unrelated passages. Negation-marker mismatch is not
a contradiction detector. Different dataset IDs do not prove independent
publishers or independent evidence. Repeated text is not corroboration.
No confidence score is calculated, no claim is marked true or false, and no
material is approved for model training by this stage.

Human review and stronger research methods are still required: source identity
and authority checks, primary-source tracing, publication dates, independence
analysis, claim-specific evidence evaluation, contradiction resolution, and
documented uncertainty. The evidence output remains separate from model weights.
