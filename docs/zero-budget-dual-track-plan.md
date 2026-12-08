# AURORA zero-budget dual-track plan

## Decision

AURORA uses two independent tracks. The Foundation Track remains an independently initialized model; the Practical Track is a separate route to a useful model without replacing AURORA's own research.

## Foundation Track — own weights

- Architecture: modern 67,127,808-parameter RMSNorm/RoPE/GQA/SwiGLU Transformer.
- Tokenizer: SentencePiece Unigram, 32K vocabulary, byte fallback.
- Context: 2,048 tokens for the initial free-GPU configuration.
- Training target: 1.4B processed training tokens.
- Per optimizer step: micro-batch 1 × 2,048 tokens × 64 accumulation = 131,072 tokens.
- Planned optimizer steps: 10,682 (about 1,400,111,104 processed tokens).
- Baseline: retain the byte-v1 model for a small matched-compute comparison.
- Storage: private Hugging Face dataset repository for corpus; private model repository for tokenizer, checkpoints and reports.
- Resume: latest/best checkpoints are uploaded every 500 steps; resume requires identical model, tokenizer, manifest and training configuration.

The 1.4B target is not a claim that the corpus already exists. The Kaggle notebook counts actual SentencePiece tokens in the training split and stops if the target is not met. Exact hashes, source-isolated splits, rights receipt, tokenizer provenance and minimum corpus-quality checks remain active.

## Practical Track — open-weight LoRA

The starter candidate is `Qwen/Qwen3-0.6B`, whose upstream Hugging Face model card declares Apache-2.0. The practical notebook applies LoRA to instruction data and saves the adapter to a separate private model repository. Retain the upstream model card and licence/notice files with the adapter.

The pretrained weights are never merged into AURORA Foundation Track checkpoints. The notebook expects separate train, validation and test JSONL files containing chat-message records. The supplied data must already be permissioned for this training use and privacy-screened.

## Text first; multimodal paused

New image, audio, video, music, document and other multimodal expansion/training is paused for this phase. Existing implementation, datasets, registry entries and artifacts are preserved. The all-lane corpus and foundation-pipeline workflows are no longer push-triggered; they remain manually dispatchable. Text-focused corpus workflows remain available.

## Free tools and storage

- Kaggle is the primary free GPU notebook target; GPU availability, session length and weekly quota vary. Measure actual tokens/second and peak memory during the first session.
- Hugging Face private repositories are used for corpus and checkpoint storage. Current Hub documentation lists 100GB private storage for free users; monitor account usage and repository history.
- GitHub remains for source code, tests and small metadata—not raw corpus files or large checkpoints.
- No paid service or billing setup is required by these templates.

## Not done yet

The five private Hugging Face repositories have now been created under `AuroraFoundation` (December 8, 2026). Repository creation does not mean data has been uploaded or training has started. No corpus has been uploaded or verified to contain 1.4B SentencePiece tokens. No SentencePiece tokenizer has been trained. Neither Foundation pretraining nor Practical LoRA training has started. No model weights have changed.

## Run both tracks in parallel

Track A and Track B are concurrent workstreams, not sequential phases. Prepare and evaluate their datasets independently, then run both notebooks in separate Kaggle sessions whenever free GPU sessions are available. They share the same Hugging Face access token but use separate private repositories and never share model weights.

- **Shared credential:** reuse the existing `HF_TOKEN` that already has both read and write access. Do not create a second token. Add the same token value to Kaggle Secrets under `HF_TOKEN` if it is not already there, and to GitHub Actions Secrets under `HF_TOKEN` for Knowledge Ocean persistence. Secret stores are separate; setting it in Kaggle does not automatically make it available to GitHub.
- **Track A repositories:** `HF_DATASET_REPO=AuroraFoundation/aurora-foundation-data` (private foundation corpus) and `HF_MODEL_REPO=AuroraFoundation/aurora-foundation-model` (private 67M model/tokenizer/checkpoints).
- **Track B repositories:** `HF_PRACTICAL_DATASET_REPO=AuroraFoundation/aurora-practical-data` (private instruction dataset with train/validation/test JSONL) and `HF_PRACTICAL_MODEL_REPO=AuroraFoundation/aurora-practical-lora` (private Qwen3-0.6B LoRA adapter/checkpoints).
- **Knowledge Ocean repository:** `HF_KNOWLEDGE_OCEAN_DATASET_REPO=AuroraFoundation/aurora-knowledge-ocean` is a separate private dataset repository used by GitHub Actions to persist cumulative candidate data. It is not the same as either training dataset.
- Keep the tracks' corpus manifests, rights evidence, tokenizer, checkpoints and evaluations separate. Never merge Practical pretrained weights into the Foundation model.

The Foundation notebook enforces the 1.4B qualified-token target and exact-sample rights/integrity gates. The Practical notebook requires its own permissioned, privacy-screened instruction dataset. A shared token does not make candidate data automatically training-approved. Compare both tracks on held-out evaluations; do not claim capability improvements without measured results.

## Persistent Knowledge Ocean storage

The text intake workflow can use a private Hugging Face dataset repository as
the durable cumulative-corpus store. Configure the repository once:

1. Reuse the existing Hugging Face token with **read and write** access. Add
   that same token value to the GitHub repository as the Actions secret
   `HF_TOKEN` if it is not already configured. The Kaggle and GitHub secret
   stores are separate, so each must be configured independently.
2. Add the GitHub Actions repository variable
   `HF_KNOWLEDGE_OCEAN_DATASET_REPO` with the value
   `AuroraFoundation/aurora-knowledge-ocean`.
3. Keep that Hugging Face dataset repository private. The workflow creates it
   privately on first upload if it does not exist, and refuses to restore from
   or upload to a public repository.

Each intake run restores the private snapshot before merging new candidates,
then uploads the verified cumulative corpus after the licence/byte audit.
GitHub Actions cache saving is best-effort only; it is no longer the sole
persistence path. The workflow artifact remains a 90-day run snapshot.

If the Hugging Face secret or repository variable is absent, the workflow
continues with its existing Actions cache and artifact behavior. No credentials
are committed to GitHub. This sync is storage, not legal clearance: candidate
records remain unapproved for training until the separate rights, privacy,
quality and split checks pass.
