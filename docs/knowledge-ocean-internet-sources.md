# Internet-wide Knowledge Ocean source strategy

AURORA is not limited to Wikipedia. The source registry separates three things:

1. **Discovery gateways** find candidate URLs and records.
2. **Original source adapters** retrieve content from the publisher, repository, archive, or official API.
3. **Evidence and rights assessment** preserves provenance and decides whether a record can progress toward a training corpus.

## Search gateways are not source licences

Google Search and Bing Search are registered as discovery-only gateways. Search snippets and result pages are not treated as the source document and are not bulk-copied. A result should lead to the original publisher page, official repository, dataset host, or an authorised API. Search visibility does not grant permission to reuse the destination content.

Common Crawl is different: it provides an index and archived web snapshots. AURORA may use its index to discover candidate pages, but each WARC record must retain its original URL, crawl timestamp, record identifier, and original publisher rights status.

## Sources catalogued

### Text and research discovery

- Wikipedia and Wikidata: current bounded adapters; retain page/entity identifiers, revisions, references, and source links.
- Wiktionary: planned lexical adapter for definitions, etymologies, and translations.
- NASA, NIST, and NIH/NLM Bookshelf: institutional scientific and biomedical sources; item-level third-party notices still matter.
- Common Crawl and Internet Archive: archived web/books discovery; original content rights remain item-specific.
- OpenAlex and Crossref: scholarly metadata and DOI discovery, not automatic full-text rights.
- Europe PMC and arXiv: research discovery; distinguish abstracts, versions, peer-review status, and each item's licence.

### Software repositories

GitHub, GitLab, and Codeberg are catalogued for the separate **code modality**. The first adapter should collect repository metadata, default branch, commit/revision, topics, declared licence, and file inventory. Only after that should a bounded code-file ingestion adapter be enabled. A public repository with no identifiable licence is not automatically training-approved. Check dependencies, vendored files, generated assets, and file-level notices.

## Modality isolation

The registry keeps one modality per ingestion run. Text collection does not silently become code collection. When the code lane is activated, it gets its own candidate discovery, rights checks, source splits, deduplication, and evaluation. The same rule applies to image, audio, music, video, mathematics, scientific data, biological sequences, geospatial, sensor, and 3D lanes.

## Preserve first; assess in stages

A source record should retain its original bytes or a bounded permitted snapshot, canonical URL, publisher, author where available, retrieval time, revision/commit, content hash, licence evidence, and modality. Claim verification status is separate from source authority. Unverified and disputed material should remain traceable with its status rather than being silently discarded.

A search result, a trusted institution, a citation, or agreement between models is not by itself proof that a claim is true. Preserve counterevidence and uncertainty.

## Training safeguards

The registry is a discovery catalogue, not a training approval list. Public accessibility, API access, or repository visibility does not itself establish training rights. The exact-sample rights gate remains mandatory before weight updates. It checks supplied evidence structure and hashes; it does not authenticate the issuer or provide legal clearance. No source in this expansion is newly approved for training.

## Current implementation status

- Active bounded adapters: Wikipedia and Wikidata (text).
- Catalogued, not yet ingested: Common Crawl, Internet Archive, OpenAlex, Crossref, Europe PMC, arXiv, GitHub, GitLab, and Codeberg.
- Google and Bing: discovery-only; no search-result scraping or direct bulk ingestion.
- Code modality: planned and isolated from the current text lane.
- No new training has been started by this registry expansion.
