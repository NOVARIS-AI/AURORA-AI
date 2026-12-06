# Wikipedia Knowledge Ocean intake

AURORA now has a separate Wikipedia knowledge-intake path. It is intentionally distinct from the 70M text trainer.

## What it does

Run:

```bash
python scripts/collect_wikipedia_knowledge.py --output-dir data/knowledge-ocean/wikipedia --max-pages 30 --topics "biology,chemistry,physics,mathematics,history,geography,Nigeria"
```

The collector uses Wikipedia's MediaWiki Action API, searches the requested topics, then fetches bounded article extracts one page at a time. It stores JSONL records containing the source extract, page ID, revision ID and timestamp, article/revision URLs, categories, outbound external links, SHA-256, and attribution/licence metadata.

It uses a descriptive User-Agent, maxlag=5, sequential requests, a pause between requests, strict response-size limits, and a hard maximum of 100 pages per run. For large-scale snapshots, use Wikimedia's published data dumps rather than trying to crawl the live site at high volume.

## Knowledge status is not a truth verdict

The intake does not delete a page because it lacks external links, and it does not silently rewrite the source text. It preserves the extract and records its evidence state. A page with external links is only marked as having evidence leads; external links are not automatically citations, independent sources, or proof.

Every record starts as source_attributed_pending_independent_claim_verification. The claim-verification layer must assess individual claims and their evidence before AURORA describes them as verified. Supported, refuted, mixed, disputed, and insufficiently supported claims should remain distinguishable in the knowledge store rather than being flattened into one answer.

This pipeline does not run an LLM reviewer, use ChatGPT-generated labels, approve training data, or update model weights. Training is a separate downstream decision with its own rights, privacy, provenance, and exact-hash gates.

## Reuse and attribution

Wikipedia text is generally offered under CC BY-SA 4.0 and GFDL, but individual pages can contain imported material or exceptions. The collector records the page and revision links, credits Wikipedia contributors, and records the CC BY-SA licence URL. Before redistributing or using material in a way that triggers licence obligations, preserve attribution and comply with the applicable licence, including share-alike requirements where they apply. Non-text media has separate per-file licensing and is not downloaded by this text collector.

Official references:
- https://foundation.wikimedia.org/wiki/Terms_of_Use
- https://www.mediawiki.org/wiki/API:Etiquette
- https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits
- https://dumps.wikimedia.org/

## Outputs

- wikipedia-knowledge.jsonl: source-attributed article records.
- wikipedia-intake-report.json: counts, errors, and explicit non-training status.

GitHub Actions can run this as a manual workflow: AURORA Wikipedia Knowledge Ocean Intake. Its artifact is a bounded snapshot, not a continuously synced full Wikipedia mirror.
