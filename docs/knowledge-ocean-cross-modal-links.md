# Knowledge Ocean cross-modal linking (text-only phase)

AURORA currently crawls and ingests **text only**. The cross-modal graph connects that text to useful resources for future modalities without downloading their binary contents.

## What the linker does

Run after the Wikipedia and Wikidata text collectors:

```bash
python scripts/build_knowledge_links.py
```

It reads their JSONL records and creates `data/knowledge-ocean/links/knowledge-graph.json`. The graph contains:
- text source nodes with adapter, source record ID, title, URL, content hash and training status;
- reference edges between collected text records when URLs match;
- metadata-only external resource nodes for linked URLs, with conservative file-extension hints (image, audio, video, music or text document);
- explicit flags that binary assets were not fetched and no training was approved or started.

The graph is deliberately conservative. A URL ending in an image extension is only a hint, not proof of its content. Unknown links remain recorded as unknown external resources. It does not infer that two records are semantically equivalent merely because their titles look alike.

## Two-way growth

In the text-only phase, discovered text records can point to future image/audio/video/music/code/scientific/geospatial/3D resources. When those modality-specific metadata manifests are introduced later, the same graph schema can link their captions, descriptions, transcripts, annotations, documentation, entity IDs, DOI and source URLs back to existing text nodes.

The future non-text adapters must preserve useful textual metadata and stable cross-references. They must not silently pull binary files into the text collector.

## Important boundaries

- One modality per ingestion run remains in force.
- This linker indexes URLs and metadata only; it does not crawl the linked resources.
- It does not decide whether a claim is true, whether a source is authoritative, or whether content may be used for training.
- Training eligibility remains separate and fail-closed.
- Preserve disputed and unverified source records with their provenance; do not erase them at intake.
