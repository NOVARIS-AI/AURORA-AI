# Knowledge Ocean → ADIPE integration

The crawler persists each extracted page as UTF-8 text under `pages/<sha256>.txt` and records its relative path in both the raw corpus and crawl manifest. This also fixes the previous manifest writer referencing a `staged_text_path` that had not been created.

## Pipeline

1. Crawl only reviewed, explicitly allowlisted hosts. The crawler obeys robots.txt and applies bounded page, depth, size and rate limits.
2. Convert the crawl into the existing multimodal manifest format:

   ```bash
   python scripts/prepare_ocean_adipe_manifest.py \
     --crawl-manifest data/knowledge-ocean/raw/crawl-manifest.json \
     --output-manifest data/multimodal/ocean-manifest.json
   ```

3. Generate the AAIA human-review pack and integrity report:

   ```bash
   python scripts/prepare_data_intelligence.py \
     --manifest data/multimodal/ocean-manifest.json \
     --staging-root data/knowledge-ocean/raw \
     --review-pack data/multimodal/ocean-aaia-candidates.json \
     --report data/multimodal/ocean-data-report.json
   ```

4. Complete every evidence field with real, specific evidence. Review the source's terms/licence and obtain appropriate permission. Robots.txt permission to crawl is not permission to train.
5. Run the existing universal AAIA gate against the completed candidate pack. Only exact-hash approved candidates can proceed to multimodal intake and the controlled dataset loader.

## Provenance and safeguards

The bridge verifies the crawler identity, allowlisted host, HTTP(S) source URL, robots-allowed flag, raw corpus text hash, declared crawl-manifest entry, staged page bytes and document counts. It preserves URL, host, title, fetch timestamp, crawl depth and crawler identity in each record's `source_context`. ADIPE carries this context into its human-review candidate pack.

The bridge does not infer training rights, claim a licence, approve AAIA, or start training. It fails closed on inconsistent or tampered artifacts. Source IDs use the source host so pages from the same publisher stay grouped when the later split builder isolates sources.

## Important limitation

This path currently handles extracted HTML text only. It does not crawl PDFs, images, audio, video, JavaScript-rendered pages, login-protected pages or paywalled content. Do not add domains unless their terms and intended use have been reviewed.
