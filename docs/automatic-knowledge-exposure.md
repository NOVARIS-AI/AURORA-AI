# Automatic Knowledge Exposure

AURORA now has a dedicated **exposure lane**. It removes the old page-by-page human approval bottleneck for ordinary exposure to permitted public web observations.

## Why two lanes?

Exposure is not endorsement. AURORA should be able to encounter accurate information, mistakes, disputed claims, opinions, and counterexamples without treating every source as correct.

The exposure lane:
- preserves source URL, host, title, timestamp, crawl depth and exact content hash;
- records source assertions as unverified observations;
- applies lightweight content labels and mechanical quality signals;
- preserves low-quality and conflicting material as attributed observations;
- quarantines obvious email, phone-number and credential patterns from normal retrieval;
- does not require a human to approve each page for exposure.

The training lane remains separate. This ledger does not grant copyright or privacy permission, establish truth, or update model weights. Before weight training, AURORA still needs a permitted training corpus, rights/privacy/safety checks, independent evaluation data, source-isolated splits and a successful training preflight. This is a dataset-level governance process, not a person manually approving every ordinary page.

## Run it

First crawl the websites whose terms and robots rules permit the intended collection:

\`\`\`bash
python scripts/crawl_knowledge_ocean.py \\
  --seeds configs/knowledge-ocean-seeds.example.txt \\
  --allow-domain example.org \\
  --output-dir data/knowledge-ocean/raw
\`\`\`

Then build the exposure ledger:

\`\`\`bash
python scripts/build_knowledge_exposure.py \\
  --crawl-manifest data/knowledge-ocean/raw/crawl-manifest.json \\
  --source-profiles configs/knowledge-source-profiles.example.json \\
  --output-dir data/knowledge-ocean/exposure
\`\`\`

Outputs:
- \`knowledge-exposure-ledger.jsonl\`: one provenance-preserving observation per page.
- \`knowledge-exposure-report.json\`: counts, labels, quarantine totals and limitations.

## What the labels mean

- \`source_assertions_not_verified\`: a source made these statements; AURORA has not established that they are true.
- \`unassessed\`: no truth judgement has been made.
- \`preserve_as_counterevidence\`: the observation may be useful when comparing competing claims.
- \`available_for_retrieval_and_analysis\`: it can be indexed for source-attributed retrieval, not silently promoted into model weights.
- \`quarantined_privacy_review\`: obvious personal-data/credential patterns were detected; keep out of normal retrieval pending review.

Source profiles classify the type and evidence role of a publisher. They do not assign a truth score or prove a licence.

## Current limitations

This is a first automated exposure ledger, not a semantic fact-checker. Labels are keyword heuristics, contradiction discovery is not yet semantic, and statement samples are extracted source text. The current crawler still requires explicit domain allowlists, obeys robots.txt, uses bounded page/depth/size limits and handles HTML text only. It does not bypass logins, paywalls, robots restrictions or other access controls.
