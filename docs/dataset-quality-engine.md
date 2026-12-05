# Dataset Quality and Classification Engine v1

This stage follows dataset curation. It adds explainable, deterministic triage signals to curated documents while preserving document IDs, source IDs, split assignment and rights-review status.

## Run it

Run once for each curated split:

```bash
python scripts/analyse_dataset_quality.py \
  --manifest data/curated/train.manifest.jsonl \
  --output data/curated/train-quality.json
```

Repeat with validation and test manifests. The output is a JSON report with per-document text statistics, a conservative English-language candidate, keyword-based domain candidates, quality flags and source references.

## What is measured

- Basic size and structure: word count, character count and heuristic sentence count.
- Text indicators: unique-word ratio, repeated-word ratio, alphabetic-character ratio and URL count.
- Language: only a conservative English candidate is emitted when simple indicators pass; otherwise language remains unknown. This is not multilingual language identification.
- Domain candidates: keyword matches for mathematics, computer science, biology, chemistry, physics, education and history. Multiple candidates can be returned.

Quality flags include very short documents, low lexical diversity, high repeated-word ratio, low alphabetic-character ratio, URL-heavy text and non-printable characters.

## Safeguards and limitations

This is heuristic triage, not a trained classifier. Keyword overlap can misclassify a document; language hints can miss English or mistake other text. Statistics cannot establish truth, educational value, originality, safety, or rights. It does not detect personal data, harmful content, misinformation, plagiarism or semantic duplication.

No document is deleted, moved to another split, fact-checked, or approved for training. The report always records `training_eligibility: not_assessed` and `training_eligibility_granted: false`. Rights review remains separate from content quality review.

Future versions should compare these heuristics against labelled samples, measure precision/recall by language and domain, and add separately evaluated safety/privacy screening. Never use these labels as ground truth without evaluation.
