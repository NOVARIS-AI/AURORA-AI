# AURORA text corpus workspace

This directory contains templates only. It contains **no training data and no approved rights receipts**.

## What belongs here

- `manifest.json`: one record per text file, including source identity, split, exact SHA-256, origin, and intended training use.
- `rights-clearance.json`: one exact-sample permission receipt per manifest record.
- `train/`, `validation/`, `test/`: the UTF-8 text files referenced by the manifest.

Keep this corpus private if the material is private or licensed for restricted use. Do not commit private data, personal information, credentials, or unapproved third-party content to this public repository.

## Required manifest record

Each sample record needs:
- unique `sample_id` and stable `source_id`
- relative `path` inside the corpus root
- exact `content_sha256` of the file bytes
- `split`: train, validation, or test
- `content_origin`: externally_authored
- `chatgpt_generated`: false
- `training_use`: model_training

Keep every source_id in exactly one split. Use different source groups for train, validation, and test to avoid leakage.

## Rights receipt

For every sample, an authorised rights holder or qualified reviewer must supply a truthful receipt with:
- matching sample_id, source_id, and SHA-256
- status `approved_for_model_training`
- scope `model_training`
- permission basis, rights holder/authority, licence or permission reference
- reviewer and review timestamp
- evidence URLs using HTTPS

A dataset card's licence field or a model's AI opinion is not enough by itself. The code checks the receipt structure and exact bytes; it does not authenticate the issuer or certify legal permission.

## Workflow

1. Put permitted UTF-8 text files in the corpus folders.
2. Fill out manifest records and calculate each file's SHA-256.
3. Obtain and record exact-sample training permission evidence.
4. Set manifest `corpus_status` to `rights_cleared_candidate_corpus` only when the required evidence has actually been obtained.
5. Run `scripts/validate_text_corpus.py` before using a GPU.
6. Only after preflight passes, run the training command in the hosted-GPU guide.

Never fabricate reviewer identities, licences, permission evidence, or clearance dates. The template intentionally starts blocked.


## Knowledge Ocean candidate pack (not training data)

The Knowledge Ocean workflow now assembles text-bearing Wikipedia, Wiktionary and Europe PMC records into a separate review pack at `data/knowledge-ocean/text-candidate-pack/`. Metadata-only scholarly and institutional catalogue rows are not included. The pack records exact text hashes and source provenance, removes exact duplicate text from the candidate set, and quarantines obvious contact/patient-identifier patterns without copying the flagged text.

Every item remains `pending_external_review`; privacy screening is only a pattern check; safety has not been assessed. The pack has no train/validation/test splits, no training rights receipts and no training manifest. It is deliberately not accepted by the 70M trainer. A qualified rights/privacy review and exact-sample receipts are still required before creating a separate training corpus.
