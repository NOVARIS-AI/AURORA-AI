# AURORA dataset source policy

## Core rule

A public download link is not a training licence. Every dataset needs source-level provenance and a documented basis for the intended use. A dataset hub is a distribution platform, not a blanket licence for every item hosted there.

AI-provider review can help identify low-quality, duplicated, unsafe, or unsupported content. It cannot grant copyright permission, determine every website's terms, or replace appropriate human/legal review when rights are unclear.

## Source categories to investigate

| Category | Potential value | Required checks |
|---|---|---|
| Original material created for AURORA | Clear control over content and scope | Confirm authorship and keep source records |
| Public-domain works | General language, history, science | Verify public-domain status for the specific work and jurisdiction |
| Explicitly licensed educational datasets | Structured explanations and subject coverage | Verify exact dataset version, licence, attribution, share-alike and intended-use conditions |
| Code datasets | Programming syntax and examples | Check repository-level licences, attribution, redistribution and training conditions |
| Web-scale corpora | Broad language coverage | Check corpus licence, upstream website terms, privacy, filtering, opt-outs and source-level rights |
| AI-generated practice examples | Targeted instruction and edge cases | Record generating model/provider, prompt, date, validation method and synthetic origin; verify factual answers independently |

## Research notes on named sources

### FineWeb

The FineWeb dataset card describes a large web-derived text corpus, notes that filtering does not remove all harmful or biased content, and identifies ODC-By 1.0 as its dataset licence. The card also says Common Crawl terms apply. Therefore, do not treat the dataset as automatically cleared for AURORA: inspect the exact version, licence obligations, applicable upstream terms, and the project's intended use before downloading or training.

Dataset card: https://huggingface.co/datasets/HuggingFaceFW/fineweb

### Common Crawl

Common Crawl's terms explain that crawled pages may be subject to separate terms from the original site owners, disclaim guarantees about truth and quality, and include specific provisions concerning AI/ML use. This makes it a source to investigate carefully, not a default corpus to ingest. Do not assume that free access to crawl files grants unrestricted model-training rights.

Terms: https://commoncrawl.org/terms-of-use

### Dataset hubs and code repositories

For any hub entry, inspect the individual dataset card, licence field, source lineage, version, and upstream terms. For code, check the licence of the actual repositories represented in the dataset. A platform's general terms do not replace those checks.

## Minimum metadata per dataset

- stable dataset name and version;
- original publisher/source URL and access date;
- exact licence identifier and a copy/link to the applicable terms;
- intended AURORA use (pretraining, SFT, evaluation, or retrieval only);
- modality and languages;
- dataset and split SHA-256 hashes;
- known filtering, privacy, and safety limitations;
- source/document-level train/validation/test assignment;
- review status and any restrictions.

## AI-assisted quality review

Use provider models to flag likely duplicates, language/topic imbalance, malformed records, unsupported factual claims, and potentially sensitive or harmful content. Preserve raw model assessments and source references. Do not allow a provider's "approved" label to change legal-review status or make a claim verified.

## Rejection and quarantine rules

Quarantine sources with unclear licence, missing provenance, personal or sensitive information without a valid basis, corrupted files, or unacceptable quality. Keep quarantined material out of training. The existing registry's pending-review status is intentional; registration is not approval.
