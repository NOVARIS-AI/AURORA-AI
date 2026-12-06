# Adaptive text discovery across the Knowledge Ocean

AURORA's adaptive query planner analyses the current text graph and proposes bounded searches for topics that appear underrepresented. The executor routes those search terms only to source adapters marked `active_adapter` in `configs/knowledge-ocean-source-registry.json`.

## Current adaptive text adapters

- **Wikipedia:** bounded article search and extract collection with page and revision provenance.
- **Wiktionary:** bounded dictionary entry search with revision provenance and attribution metadata.
- **OpenAlex and Crossref:** bibliographic metadata discovery only. The executor does not fetch abstracts or article full text through these providers.
- **NASA NTRS:** technical report catalogue metadata only.
- **NIST Publications:** official publication search titles and links only; item notices and embedded rights remain unassessed.
- **NCBI Bookshelf:** book and report bibliographic summaries through NCBI E-utilities; no chapters or full text are fetched.

The workflow caps one adaptive pass at 10 query terms, 10 Wikipedia pages, 20 Wiktionary entries, 5 OpenAlex/Crossref metadata records per provider and 3 institutional catalogue records per provider. Each underlying adapter retains its own response-size limits and request pacing. No arbitrary URLs from a query plan are fetched.

## What this does not mean

- Query coverage is a heuristic, not a measure of everything known by AURORA.
- A search result, dictionary entry, citation, DOI or metadata record is not automatically a verified claim.
- Open-access metadata is not a training licence.
- Public accessibility does not establish permission for model training.
- New records remain unverified and training-ineligible until separate evidence and rights gates are satisfied.
- The current adaptive executor is text-only. It does not download image, audio, music, video, code archives or other binary assets.

The final workflow merges adaptive records into the knowledge graph and reruns intake triage. It does not update model weights.
