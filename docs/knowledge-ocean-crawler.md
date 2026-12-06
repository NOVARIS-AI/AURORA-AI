# Knowledge Ocean crawler

The Knowledge Ocean crawler is a bounded, permission-aware collection tool. It fetches raw HTML from user-specified seed URLs, restricted to an explicit domain allowlist, and stores extracted text plus provenance metadata.

The crawler's job is collection, not truth judgement. Its output can enter AURORA's automatic **exposure lane** without a human approving every individual page. Exposure is separate from endorsement and model-weight training.

## Run

Copy `configs/knowledge-ocean-seeds.example.txt` to `configs/knowledge-ocean-seeds.txt`, add source URLs you are permitted to access, and run:

```bash
python scripts/crawl_knowledge_ocean.py \
  --seeds configs/knowledge-ocean-seeds.txt \
  --allow-domain example.org \
  --max-pages 20 --max-depth 1 \
  --output-dir data/knowledge-ocean/raw
```

Then build the exposure ledger:

```bash
python scripts/build_knowledge_exposure.py \
  --crawl-manifest data/knowledge-ocean/raw/crawl-manifest.json \
  --source-profiles configs/knowledge-source-profiles.example.json \
  --output-dir data/knowledge-ocean/exposure
```

## What exposure means

- Each observation retains its source URL, publisher host, title, fetch time, crawl depth and exact content hash.
- Source statements are stored as unverified observations, not facts.
- Content labels and mechanical quality signals help organise the information.
- Disagreements and low-quality material can be retained as attributed counterevidence.
- Obvious email, phone-number and credential patterns are quarantined from normal retrieval.
- **No page-by-page human approval is required for ordinary exposure.**
- Source profiles describe source type and evidence role; they do not certify reliability, truth or training rights.

See [Automatic Knowledge Exposure](automatic-knowledge-exposure.md) for the ledger schema and limitations.

## Collection controls

- Explicit host allowlist; only same-allowlist links are followed.
- `robots.txt` is checked and a policy read failure blocks crawling that host.
- Redirects are blocked rather than silently followed to a new host.
- Non-public IP destinations and embedded URL credentials are rejected.
- Only HTML/XHTML is extracted; scripts, styles, navigation and footer regions are skipped.
- Default 20 pages, depth 1, two-second delay, 1 MB maximum per page.
- Hard limits: 500 pages, depth 5, minimum one-second delay.
- No login, paywall, robots or other access-control bypass.

## Exposure is not training approval

The exposure lane does not claim that statements are true, does not infer copyright or privacy permission, and does not update model weights. Before training, the project must assemble a dataset whose intended use is permitted, complete appropriate rights/privacy/safety checks, isolate train/validation/test sources, and pass a successful training preflight. This is a dataset-level governance process, not manual approval of every page for ordinary exposure.

The existing ADIPE/AAIA path remains available for preparing and approving material for weight training. Its strict checks apply to promotion into training, not to basic source-attributed exposure.

## Current limitations

This is an initial bounded crawler and heuristic exposure ledger, not a general-purpose search engine or semantic fact-checker. It does not render JavaScript, parse PDFs, discover sitemaps, crawl the whole web, rank source credibility, semantically cluster pages, or verify facts. It requires explicit seed URLs and a domain allowlist.
