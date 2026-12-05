# First AURORA dataset intake

## What this first run is training

The first foundation experiment trains AURORA's own randomly initialised, decoder-only Transformer on **next-byte prediction**. Given a sequence of UTF-8 bytes, the model learns to predict the next byte. The training loop updates AURORA's weights to reduce prediction loss.

This is a language-modelling baseline. It does not directly teach factual verification, instruction following, reasoning, browsing, or tool use. Those require later datasets, objectives, software environments, and separate evaluations.

## What data is needed

Prepare two separate local UTF-8 plain-text files:

- **Training corpus:** material explicitly permitted for model training and appropriate for a small language-modelling experiment.
- **Independent test corpus:** separate material from an appropriate source, never included in training or used to tune the run. It is reserved for final evaluation.

The current tiny configuration uses a context window of 128 bytes. Each corpus must be long enough for a valid split/evaluation; larger and more diverse corpora are generally more useful, but do not increase size by ingesting material with unclear rights.

Good first-source candidates to investigate:
- Original explanations, notes, and examples written by the project contributors, with authorship and permission recorded.
- Public-domain texts whose status has been checked for the specific work and relevant jurisdiction.
- Educational datasets with an explicit licence that permits the intended model-training use, after checking the exact version, attribution/share-alike obligations, upstream terms, and privacy/safety limitations.

Do not assume that a dataset is cleared merely because it is downloadable, hosted on a dataset hub, described as open, or accessible through a website. Do not use Common Crawl or an arbitrary web scrape as the default first corpus.

## Intake checklist

For each source, record:

- dataset/work title and exact version;
- original publisher and source URL;
- access date;
- exact licence and link/copy of its terms;
- why the licence/permission covers AURORA model training;
- author/creator or upstream lineage where known;
- language, subject, and format;
- known privacy, safety, quality, and bias limitations;
- intended split and intended use;
- local file SHA-256 after download/preparation.

Keep the training and test sources independent. Do not split near-identical copies of the same work across train and test. The current automated checks catch exact hashes and some exact-document overlap; they do not detect paraphrases or all forms of leakage.

## What to do when files are ready

1. Audit each file with `scripts/audit_dataset.py`.
2. Register each source with `scripts/register_dataset.py`, using exact source, licence, permission basis, intended use, and split metadata.
3. Review the original terms yourself with an appropriate adult/rights-holder where needed. Only then record a source-hash-bound approval using the dataset review workflow.
4. Curate, classify, build a training mixture, and run the first-experiment preflight.
5. Launch only after preflight reports readiness and the independent test corpus is registered under the `test` split.

See [dataset source policy](dataset-source-policy.md), [dataset registry](dataset-registry.md), [dataset mixture preparation](dataset-mixture-and-training-preparation.md), and [first foundation experiment](first-foundation-experiment.md).

## Current stop condition

No training corpus or independent test corpus is bundled in this repository. Synthetic test fixtures validate the software only; they are not AURORA's training data. **Do not launch training until real, appropriately permitted files have been supplied, reviewed, registered, and passed preflight.**

The first run is expected to be a small engineering baseline. Report training/validation/test loss and metadata; do not describe a lower byte-level loss as proof of reasoning or general intelligence.
