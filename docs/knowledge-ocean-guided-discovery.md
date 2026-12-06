# Guided discovery, not a hand-supplied corpus

AURORA is **not being handed a fixed bundle of training examples**. The Knowledge Ocean is being shown what kinds of text are useful, where to discover it, and how to preserve provenance so the system can expand discovery itself.

The current implementation is a deterministic guidance layer, not a learned autonomous crawler. It:
- describes useful text categories, including captions, transcripts, annotations and documentation that support future modalities;
- scores source records for discovery priority using available provenance, references, methods, stable IDs and cross-modal metadata;
- preserves every candidate, including low-priority and uncertain records;
- keeps truth status unverified and training eligibility unapproved;
- does not fetch binary media or decide legal rights.

Run it with:
```bash
python scripts/triage_text_intake.py \
  --input data/knowledge-ocean/wikipedia/wikipedia-knowledge.jsonl \
  --input data/knowledge-ocean/wikidata/wikidata-knowledge.jsonl \
  --output data/knowledge-ocean/triage/text-intake-triage.json
```

The guidance is a map for discovery, not a list of facts to memorise. Source/topic seeds are starting points, not the boundary of what AURORA may discover. The scoring is a prioritisation heuristic only: it does not verify claims, prove a source is trustworthy, or grant training permission. A low score never silently deletes a record.

The next evolution can add feedback from source quality investigations and graph coverage gaps to suggest new domains and queries. Any such adaptation must remain bounded, auditable, and preserve provenance.
