# Adaptive Knowledge Ocean discovery

AURORA's text lane now has a bounded query planner that looks at the currently collected text records and the cross-modal text taxonomy. It suggests search queries for underrepresented topics such as phonetics, acoustics, image captions, video transcripts, scientific methods, sequence annotations and software documentation.

The planner does **not** fetch content by itself. It produces an auditable query plan for the existing source-specific collectors to consider. The plan records why each query was suggested, which future modality it supports, and that no fetch was authorised.

Run:
```bash
python scripts/plan_adaptive_discovery.py \
  --input data/knowledge-ocean/wikipedia/wikipedia-knowledge.jsonl \
  --input data/knowledge-ocean/wikidata/wikidata-knowledge.jsonl \
  --input data/knowledge-ocean/additional-text/wiktionary/wiktionary-knowledge.jsonl \
  --output data/knowledge-ocean/triage/adaptive-query-plan.json \
  --max-queries 30
```

This is a first adaptive feedback loop: corpus coverage -> query suggestions -> source-specific discovery -> new provenance-bearing records -> updated coverage. It is not yet a self-modifying AI agent. Source selection, robots checks, rate limits, privacy checks, rights assessment and training gates remain separate controls. An absent topic in a small snapshot is only a local coverage gap, not proof that AURORA does not know it or that the topic is globally missing.
