# Bounded dataset discovery and review pipeline

Run from the repository root:

    python scripts/run_dataset_discovery.py --max-datasets 4 --sample-rows 3

Optional search terms can be repeated with --search-term.

## Five connected stages

1. Discover public dataset cards through the Hugging Face dataset API, using the hub
   already recorded in AURORA's resource catalogue.
2. Record dataset ID, URL, revision/commit when available, last-modified time, card
   licence claim, tags, language, task categories, size categories and viewer splits.
   Missing revisions remain explicitly unpinned; card licence text is not legal clearance.
3. Inspect at most five rows per dataset through the public dataset viewer. Extract
   known text fields only. Obvious email, phone and credential patterns are quarantined.
   This is a lightweight screen, not comprehensive personal-data detection.
4. Preserve dataset, revision, config, split and row-index provenance. Claims remain
   unverified and are not merged or auto-resolved across sources. ADIPE detects exact
   duplicates; distinct observations remain attributed.
5. Route staged samples through ADIPE and the universal AAIA gate. ADIPE hashes bytes,
   detects exact duplicates, reports source groups and creates an unapproved review
   pack. AAIA blocks candidates while human rights, privacy, safety, quality and
   evaluation evidence remains pending.

## Outputs

- dataset-discovery.json: source cards, revisions, splits and sample summaries.
- sample-manifest.json: provenance-rich sample manifest.
- staging/: extracted text artifacts held for review.
- adipe-report.json: integrity, duplicate, source-group and heuristic checks.
- aaia-review-pack.json: candidate evidence templates, not approvals.
- aaia-assessment.json: explicit AAIA decisions.

## Boundaries

No full corpus is downloaded. Dataset API access does not prove training permission.
Card licence metadata can be missing or inaccurate. The privacy scanner can miss
personal information; exact samples need review. Unsupported viewer datasets are
reported as unavailable rather than downloaded by another route. No train/validation/
test split is assigned here. No training is launched, no paid compute is used, and
no model weights change.
