# Additional text Knowledge Ocean adapters

This phase adds two text-source families while preserving the one-modality-per-run rule.

## Wiktionary

The official English Wiktionary MediaWiki API is used for bounded definition/entry extracts. Records preserve page/revision identifiers, revision time, source URL, retrieval time, SHA-256 and attribution/reuse metadata. Entry content is generally under CC BY-SA/GFDL, but imported material and page-specific notices still need checking. A definition is source material, not automatically verified truth.

## Scholarly discovery: OpenAlex and Crossref

The adapters query official APIs and collect bibliographic metadata: titles, DOI, authors, year, type, landing-page URL and available open-access metadata. They deliberately do **not** fetch abstracts or publisher full text. An open-access flag is a discovery hint, not a licence; each linked work needs its own licence/rights assessment.

## Run

```bash
python scripts/collect_text_sources.py --max-wiktionary-entries 40 --max-research-per-provider 10
python scripts/build_knowledge_links.py
```

Outputs are JSONL plus reports under `data/knowledge-ocean/additional-text/`. The graph builder is updated in the workflow to include these records. No binary assets are downloaded, no source is marked truth-verified, and no model training is started or approved by these collectors.
