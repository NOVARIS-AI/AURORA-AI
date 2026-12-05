# Knowledge Ocean crawler

The Knowledge Ocean crawler is a bounded, permission-aware collection tool. It does not itself teach the model. It fetches raw HTML from a user-specified list of seed URLs, restricted to an explicit domain allowlist, and stores text plus provenance metadata in a staging JSONL file.

See the [Knowledge River pipeline](knowledge-river.md) for the next processing stage and the [AAIA universal gate](aaia-universal-learning-gate.md) for mandatory intake review.

## Run

Copy `configs/knowledge-ocean-seeds.example.txt` to `configs/knowledge-ocean-seeds.txt`, add reviewed URLs, and then run:

```bash
python scripts/crawl_knowledge_ocean.py \\
  --seeds configs/knowledge-ocean-seeds.txt \\
  --allow-domain example.org \\
  --max-pages 20 --max-depth 1 \\
  --output-dir data/knowledge-ocean/raw
```

Use only domains and content whose terms, licence, and permissions allow this collection and intended research use. Never attempt to access private accounts, login-only pages, paywalls, or disallowed paths.

## Controls

- Explicit host allowlist; only same-allowlist links are followed.
- `robots.txt` is checked and a policy read failure blocks crawling that host.
- Redirects are blocked rather than silently followed to a new host.
- Non-public IP destinations and embedded URL credentials are rejected.
- Only HTML/XHTML is extracted; scripts, styles, navigation and footer regions are skipped.
- Default 20 pages, depth 1, two-second delay, 1 MB maximum per page.
- Hard limits: 500 pages, depth 5, minimum one-second delay.
- Each captured document records URL, host, title, fetch timestamp, crawl depth and SHA-256.

## AAIA gate: no bypass

Output is labelled `raw_pending_aaia`, with `training_eligible: false`. The crawler never creates an AAIA approval receipt, registers training data, installs software, or changes model weights. Each document must be individually assessed using its exact content hash and evidence for source/version, provenance, permission basis, privacy, safety, quality, human review and evaluation plan. A human must confirm the relevant source terms and rights; the gate's metadata checks do not independently prove copyright ownership or factual truth.

After approval, a source can be registered in the knowledge split and processed by Knowledge River. Extracted claims remain unverified until separately checked. Any training use requires a distinct approved training corpus and independent held-out evaluation corpus.

## Current limitations

This is an initial bounded crawler, not a general-purpose search engine. It does not render JavaScript, parse PDFs, discover sitemaps, crawl the whole web, rank source credibility, semantically cluster pages, or verify facts. It requires an explicit seed list and domain allowlist.


For each approved page, register the corresponding `staged_text_path` as a
`knowledge` split using `scripts/register_dataset.py`, with the actual source,
licence and permission basis. Record a separate human rights review with
`scripts/review_dataset.py`. Then process the registered knowledge sources
through Knowledge River using the AAIA report. The exact page file hash is what
AAIA approves and what the registry/Knowledge River verify.
