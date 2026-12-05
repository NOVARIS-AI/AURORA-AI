# AURORA Knowledge River — first processing engine

## What it does

The Knowledge Ocean is the collection of raw, registered datasets. The Knowledge
River is the first processing pass that turns selected local text into organised,
source-linked records.

Run it after registering a dataset in the `knowledge` split:

```bash
python scripts/process_knowledge_river.py \
  --registry data/manifest.jsonl \
  --output knowledge/river-bundle.json
```

The command:
1. reads registered dataset records from the manifest;
2. checks each file still matches its registration SHA-256;
3. normalises whitespace and segments text into paragraphs;
4. removes exact duplicate paragraphs while preserving duplicate-to-original links;
5. groups segments using repeated keywords (a transparent heuristic);
6. extracts sentence candidates and links each to its source segment and source dataset;
7. marks every candidate as `unverified`.

Use `--splits train validation test knowledge` only when you deliberately want
to process those registered splits together. By default, only `knowledge` is
processed so training and evaluation corpora are not accidentally mixed into
the knowledge store.

## Output structure

The JSON bundle contains:
- source records with dataset hashes, split and provenance;
- normalised text segments with source line references;
- exact duplicate links;
- keyword-based topic groups;
- candidate claims with source pointers and explicit unverified status;
- a summary and a record of the processing policy and limitations.

## What it does not do yet

This is a deterministic text-organisation prototype, not an autonomous researcher.
It does not browse the internet, judge source credibility, prove claims, understand
semantic contradictions, or decide which claim is true. Keyword groups are not
semantic clusters. Sentence candidates are not necessarily factual claims.
Multiple pages repeating a statement are not automatically independent evidence.

Rights review remains separate. The pipeline preserves each source's rights-review
status and does not make a dataset legally cleared or eligible for model training.
No model weights are updated by this command.

## Next research stages

1. Add document-format adapters with source-location preservation.
2. Add semantic deduplication with human-reviewed thresholds.
3. Build claim/evidence records that distinguish primary evidence, commentary,
   opinion and quoted material.
4. Add source independence and contradiction analysis with explicit uncertainty.
5. Add a human-reviewed knowledge store and only then create training examples
   under a separate rights and quality gate.


## Knowledge Ocean crawler

For the complete crawl → per-page AAIA worksheet → approval → registry → Knowledge River sequence, see [Knowledge Ocean crawler](knowledge-ocean-crawler.md).


The crawler is the collection arm of the Knowledge Ocean. It starts from URLs
you explicitly supply and only follows links on the explicitly allowed hosts.

Example:

```bash
python scripts/crawl_knowledge_ocean.py \\
  --seeds configs/knowledge-ocean-seeds.txt \\
  --allow-domain example.org \\
  --max-pages 20 --max-depth 1 \\
  --output-dir data/knowledge-ocean/raw
```

Copy `configs/knowledge-ocean-seeds.example.txt` to `configs/knowledge-ocean-seeds.txt` first. Add one reviewed URL per line; blank lines and lines beginning with
`#` are ignored. Add each permitted host with a separate `--allow-domain`.
Use only sites whose terms and licences permit the intended collection and
research use. Do not crawl private accounts, login-only pages, paywalls, or
sites that prohibit automated access.

### Safety and limits

- Checks `robots.txt` and fails closed if the policy cannot be read.
- Uses an explicit host allowlist and does not follow redirects automatically.
- Rejects non-public network destinations and embedded URL credentials.
- Only extracts HTML/XHTML, with a configurable page-size limit.
- Defaults to 20 pages, depth 1 and a two-second delay; delay cannot be below
  one second. Hard limits cap page count at 500 and depth at 5.
- Stores raw text, source URL, title, fetch time, depth and SHA-256 in JSONL,
  plus a crawl manifest.
- Does not execute page scripts, download binary files, bypass access controls,
  or automatically crawl the entire internet.

### AAIA hand-off

The crawler's output is a raw staging artifact. It does not decide whether a
page is accurate, lawful to reuse, safe, private, or suitable for model training.
Each document hash must be assessed by AAIA with source/version, provenance,
permission basis, privacy, safety, quality, human review and evaluation-plan
evidence. Only then can a human-reviewed source be registered and passed to
Knowledge River. Knowledge River's extracted claims remain unverified until
separately checked. Training requires its own approved training corpus and
held-out evaluation set.

The current crawler is a bounded first implementation, not a high-scale web
indexer: it does not yet support JavaScript-rendered pages, PDFs, sitemap
discovery, distributed crawling, semantic search, or automatic fact checking.
