# AURORA foundation readiness and reference evaluation

## What the reference comparison means

AURORA records public architecture-scale references from the EleutherAI Pythia model cards:
- Pythia-70M: 70,426,624 total parameters, 6 layers, hidden width 512, 8 attention heads.
- Pythia-160M: 162,322,944 total parameters, 12 layers, hidden width 768, 12 attention heads.

These are scale references, not claims that AURORA is equivalent. AURORA currently uses a small decoder-only Transformer with a 256-entry UTF-8 byte vocabulary. Its parameter count, context size, tokenizer, data, training-token budget and compute differ substantially. Parameter count alone does not establish quality.

## Run the architecture audit

```bash
python scripts/audit_foundation.py --output runs/foundation-audit/report.json
```

To measure a trained AURORA checkpoint on a separate, permitted held-out text file:

```bash
python scripts/audit_foundation.py \
  --checkpoint path/to/aurora-checkpoint.pt \
  --evaluation-text path/to/independent-heldout.txt \
  --output runs/foundation-audit/report.json
```

The report includes parameter count, finite forward-pass checks, byte-level negative log-likelihood, bits per byte and a uniform-byte baseline. Do not compare byte-level perplexity directly with token-level perplexity from a different tokenizer. A fair direct comparison against Pythia requires loading and evaluating the reference checkpoint on the exact same held-out examples and reporting tokenizer-aware metrics; published leaderboard scores are not substituted.

Keep evaluation data outside training. Public benchmarks can leak into web-scale corpora, so use an independent held-out corpus and include contamination checks. Static benchmark results should be treated as potentially contaminated; freshly generated deterministic tasks and source-isolated splits provide additional evidence.

## The final training workflow

Use **AURORA Foundation Pipeline** in GitHub Actions. It runs bounded public-data discovery, modality inventory, bounded structured-row ingestion, the rights preflight, and the base-foundation audit in one job. The discovery samples remain candidates only: they are not silently converted into training data.

For an actual multimodal weight-update run, the repository must contain:
- `data/multimodal/manifest.json`
- `data/multimodal/intake-report.json`
- `data/multimodal/aaia-report.json`
- `data/multimodal/splits.json`
- exact staged files beneath `data/multimodal/staging/`
- `data/multimodal/rights-clearance.json`, with one exact sample/source/hash clearance per training, validation and test record.

Set the workflow's `launch` input to true only after those files are present. The trainer rechecks hashes, AAIA receipts, source-isolated splits and rights evidence before changing weights. The rights receipt validator checks its structure and exact hashes; it does not authenticate the issuer or independently decide legal permission. Do not fabricate approvals.

The current discovery pipeline's latest known result had 24 candidates, 4 structured rows staged, 2 quarantined and zero training-approved samples. Therefore discovery alone cannot start real knowledge training. The workflow deliberately fails closed if the separately prepared corpus or exact rights receipt is absent.

## Current foundation verdict

The existing tiny bootstrap checkpoint proves that AURORA's training code can update weights on a tiny project-authored byte corpus. It does not establish broad knowledge, useful language ability, reasoning, or multimodal competence. The foundation audit is a measurement tool, not a pass that automatically certifies the model as strong.
