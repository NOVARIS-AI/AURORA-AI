# First foundation corpus: source assessment and selection

**Decision: no third-party corpus is approved yet.** This document narrows the candidates for a small first experiment; it does not grant permission or mark any source as cleared.

## What the first run needs

AURORA v0.1 is a byte-level language model. Its first objective is next-byte prediction over UTF-8 text. The starter run needs:
- a small, diverse training corpus whose individual contents are permitted for model training;
- a separate, independent test corpus with its own source records;
- exact source/version/licence/permission notes and stable SHA-256 hashes.

This is general language-model pretraining, not a subject-specific tutor dataset. Classic prose can teach text regularities, but it is not enough to teach modern science, mathematics, factual accuracy, instruction following, or Nigerian curricula. Those need later, separately sourced and evaluated mixtures.

## Candidate assessment

| Candidate | What its source documentation says | Main concern | Current decision |
|---|---|---|---|
| Individual Project Gutenberg works | Project Gutenberg offers public-domain works in the United States, but its terms and each book record must be checked. | Public-domain status can differ by country; terms/trademark and individual work status matter. | Investigate individual works only; not blanket-approved. |
| Common Pile LibreTexts subset | The dataset card says it collects textbook sections whose page-level notices indicate public domain, CC BY, CC BY-SA, or GFDL, and carries per-document licence metadata. | Its own card warns that licence laundering and inaccurate metadata can result in incorrect labels. | Useful candidate for careful document-level review; do not bulk-approve. |
| Large Gutenberg-derived Hugging Face collections | Some dataset cards describe public-domain source works and a separate licence for the compilation. | Large downloads are unsuitable for the first phone/i3 workflow; each source work's rights still need checking. | Do not use for the first small experiment. |

### Source references

- Project Gutenberg terms: https://www.gutenberg.org/policy/terms_of_use.html
- Project Gutenberg catalogue: https://www.gutenberg.org/
- Common Pile LibreTexts dataset card: https://huggingface.co/datasets/common-pile/libretexts
- Hugging Face dataset-card documentation: https://huggingface.co/docs/hub/datasets-cards
- Example large Gutenberg-derived collection and its stated limitations: https://huggingface.co/datasets/disco-jack-basement/byob-pd-book-corpus

The Common Pile LibreTexts card reports per-document licence metadata, but also explicitly warns that licence laundering or inaccurate metadata can cause an incorrect licence assignment. That warning is why this is a review candidate, not an approved corpus. The large public-domain collection above reports tens of gigabytes, which is not a sensible first download for the project's current hardware constraints.

## Recommended first-data strategy

1. **Prefer original text created by project contributors** for a small pilot, with written confirmation from each author that AURORA may use it for model training. Keep attribution and source files.
2. **Add a small number of individually reviewed public-domain works** only after checking the work's record, author/death/date facts, source-country status, applicable Nigerian rules, and source terms. Ask a trusted adult or rights holder to help where the legal position is unclear.
3. **Keep the test corpus independent.** Use separate works or a separate independently licensed source. Do not split chapters or near-duplicate editions from one work across training and test.
4. **Do not ingest a whole hub, website, or crawl.** Select only specific documents with traceable rights metadata.
5. **Keep subject balance honest.** The first tiny run is only a language-modelling engineering baseline. Later mixtures should deliberately cover mathematics, science, computing, general prose, and relevant local educational material under appropriate rights.

## Required record for every source

Before registration, record all of the following in the source review notes:
- dataset/work title and exact version or edition;
- original publisher and direct source URL;
- access date and local file SHA-256;
- exact licence and link/copy of the licence or terms;
- document-level licence where a collection contains mixed works;
- explicit reason the terms permit the intended AURORA model-training use;
- author/creator and source lineage where available;
- language, subject, format, and known quality/privacy/safety/bias limitations;
- intended split: train or test;
- reviewer and date, plus unresolved questions.

The existing registry accepts source, licence, and permission-basis text, but those are operator-supplied claims. Its pending-review status must remain until the original source terms have been checked. A complete metadata form is not proof of permission.

## Do not launch yet

No dataset has been downloaded, supplied, registered, or approved by this assessment. No training has started and no checkpoint exists. The next real action is to provide or prepare the actual local text files and their source records, then run the existing audit, registry, curation, review, mixture, and first-experiment preflight steps.

See [the source policy](dataset-source-policy.md), [dataset registry](dataset-registry.md), [dataset mixture guide](dataset-mixture-and-training-preparation.md), and [first foundation experiment](first-foundation-experiment.md).
