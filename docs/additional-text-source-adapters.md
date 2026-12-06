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


## Institutional science discovery: NASA, NIST and NIH/NLM Bookshelf

The institutional adapter adds three metadata-only discovery routes:

- **NASA NTRS:** bounded search of the NASA Technical Reports Server catalogue. It preserves citation identifiers, titles, author/date fields and canonical citation URLs.
- **NIST Publications:** bounded searches of the official NIST publications catalogue. It records publication links and titles only; the page and any embedded or third-party material still need item-level rights review.
- **NCBI Bookshelf:** uses NCBI E-utilities to search the Books database and retrieve bibliographic summaries. It does not fetch book chapters or full text.

Run all current text-source collectors:

```bash
python scripts/collect_text_sources.py \
  --max-wiktionary-entries 40 \
  --max-research-per-provider 10 \
  --max-institutional-per-provider 5
```

Institutional records are written to `data/knowledge-ocean/additional-text/institutional/institutional-metadata.jsonl`. The adaptive collector also routes its text query terms to these three catalogue adapters, with a smaller per-provider limit.

These are discovery adapters, not endorsements of every publication or its claims. The adapters store catalogue metadata only; they do not download full text, infer public-domain status, certify rights, or approve training. NIST Standard Reference Data, contractor-authored material, publisher-owned Bookshelf content, figures, tables and other embedded works can have distinct terms. Check each item notice before any later reuse.


## Research discovery: arXiv and Europe PMC

Two more bounded, metadata-only adapters are active in the text lane:

- **arXiv:** uses the official Atom API and preserves versioned identifiers, titles, authors, dates, categories and DOI metadata. Requests are separated by the three-second delay recommended by arXiv. Abstracts and manuscript files are not downloaded; preprint status is not peer-review verification.
- **Europe PMC:** uses the official REST API's lightweight result format and records bibliographic metadata plus available open-access indicators and item licence fields. Abstracts and full text are not downloaded. Open-access status is not itself a training licence.

Both write JSONL records beneath `research/`. The adaptive text collector routes coverage-gap searches to these sources too. Every record remains `not_assessed_not_approved`; later full-text intake must verify the exact article/version licence, source terms, privacy and content scope before any training consideration.
