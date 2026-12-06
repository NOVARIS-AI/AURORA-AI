# AURORA Data Intelligence & Preparation Engine (ADIPE)

ADIPE bridges curated staged material and AAIA's universal learning gate. It audits a multimodal manifest, verifies exact file bytes, detects exact duplicates, groups samples by source, and creates an automated-AAIA candidate pack.

## Run

    python scripts/prepare_data_intelligence.py --manifest data/multimodal/manifest.json --staging-root data/multimodal/staging --review-pack data/multimodal/aaia-candidates.json --report data/multimodal/data-intelligence-report.json

The manifest uses the existing modality schema. Each record includes sample_id, source_id, modality, artifact_ref, media_type, content_sha256, and modality-specific metadata. The staging root contains the referenced files.

## Outputs

- aaia-candidates.json: one traditional_training_data candidate for each unique verified artifact. Evidence fields remain pending until the automated rights, privacy, safety, quality and evaluation checks produce verifiable results.
- data-intelligence-report.json: byte-integrity results, blocked records, exact duplicate links, modality counts, and source groups.

After automated evidence checks populate the candidate records, run scripts/run_learning_gate.py against the pack. Only an AAIA report approving the exact content hash can be used by downstream multimodal intake and the dataset loader.

## Safety and limits

ADIPE does not infer licences, grant permission, establish truth, perform semantic deduplication, decode media, verify factual claims, assign final dataset splits, or train the model. It does not execute files. A hash match proves byte identity only. Publicly reachable content is not automatically licensed for model training. Keep all items from one source group together when assigning train/validation/test splits.

The review pack is a template, not an approval. Never replace pending fields with invented evidence. A real training run remains blocked until data rights, privacy, safety, quality, automated checks, AAIA, modality decoding, and source-isolated split preflight all pass.


## Preliminary quality signals

For text-like records, ADIPE now reports readable character/word counts and heuristic warnings for very short text, decoding replacement characters, control-character noise, and extreme repetition/low vocabulary variety. The candidate review pack carries these signals so a human reviewer can prioritise suspicious samples. Binary and structured modalities are explicitly marked not assessed by these text heuristics and still require modality-specific review.

These are triage signals only: a clean result does not establish factual accuracy, educational value, licence rights, consent, safety, or training eligibility. No quality signal automatically approves or rejects a sample.


## No manual review dependency

ADIPE does not create a human task queue. It emits machine-readable candidate records for downstream automated checks. Suspicious text is flagged for additional automated analysis; it is not sent to a nonexistent human workforce. If automated checks cannot establish permission, privacy or safety status, the sample remains blocked from model-weight training while its permitted source-attributed observation may remain in the exposure store.
