# AURORA zero-budget dual-track plan

## Decision

AURORA uses two independent tracks. The Foundation Track remains an independently initialized model; the Practical Track is a separate route to a useful model without replacing AURORA's own research.

## Foundation Track — own weights

- Architecture: modern 67,127,808-parameter RMSNorm/RoPE/GQA/SwiGLU Transformer.
- Tokenizer: SentencePiece Unigram, 32K vocabulary, byte fallback.
- Context: 2,048 tokens for the initial free-GPU configuration.
- Aspirational planning target: about 1.4B processed training tokens; this is not verified corpus volume. First run the cleared-source volume audit, then set the operational target and optimizer steps from the measured rights-cleared corpus.
- Per optimizer step: micro-batch 1 × 2,048 tokens × 64 accumulation = 131,072 tokens.
- Illustrative optimizer steps at the aspirational 1.4B-token target: 10,682 (about 1,400,111,104 processed tokens); recalculate after the cleared-corpus audit.
- Baseline: retain the byte-v1 model for a small matched-compute comparison.
- Storage: private Hugging Face dataset repository for corpus; private model repository for tokenizer, checkpoints and reports.
- Resume: latest/best checkpoints are uploaded every 500 steps; resume requires identical model, tokenizer, manifest and training configuration.

The 1.4B figure is an aspiration, not a claim that the corpus exists. The immediate gate is `scripts/audit_text_source_volume.py`: count only exact-hash, rights-reviewed, privacy/safety/quality-approved material. Set the operational token target from that measured volume before training authorization. The notebook must count actual SentencePiece tokens and stop when its configured operational target is not met. Exact hashes, source-isolated splits, rights receipt, tokenizer provenance and minimum corpus-quality checks remain active.

## Practical Track — open-weight LoRA

Several open-weight bases can be adapted, one adapter per base, and compared on the same fixed task set. The bases and their settings live in `configs/practical-open-weight-lora.json`; the notebook's `BASE_ID` setting picks one per run.

| Base ID | Role | Loading | Licence on the model card |
| --- | --- | --- | --- |
| `qwen3-0.6b` | Pipeline test | fp16 LoRA | Apache-2.0 |
| `qwen3-4b` | Primary candidate | 4-bit QLoRA | Apache-2.0 |
| `smollm3-3b` | Alternative | 4-bit QLoRA | Apache-2.0 |

Start with Qwen3-4B. Use 4-bit NF4 QLoRA, rank 8, sequence length 1024, micro-batch 1 and gradient accumulation 16 as the initial settings; measure actual memory, throughput and stability on Kaggle. Alpha 16 is the implementation default because the plan specifies rank but not alpha. SmolLM3-3B is the alternative. Qwen3-0.6B remains an optional pipeline smoke test, not the main practical candidate. Ministral 3 is recorded because it is named in the upgraded plan, but the current generic notebook deliberately blocks it until its model-specific conditional-generation loader and tokenizer are validated. The 8B Ministral option is deferred until the 4B result and compute constraints justify it. The practical notebook saves each supported adapter under `adapters/<base_id>/` in the separate private model repository. Retain the upstream model card and licence/notice files with the adapter, and re-read the card before training. The 3B and 4B paths have not yet been run on Kaggle.

The pretrained weights are never merged into AURORA Foundation Track checkpoints. The notebook expects separate train, validation and test JSONL files containing chat-message records, and optionally a fixed `eval_tasks.jsonl`. The supplied data must already be permissioned for this training use and privacy-screened. See [dual-track evaluation](dual-track-evaluation.md) for how adapters are compared with their bases.

## Text first; multimodal paused

New image, audio, video, music, document and other multimodal expansion/training is paused for this phase. Existing implementation, datasets, registry entries and artifacts are preserved. The all-lane corpus and foundation-pipeline workflows are no longer push-triggered; they remain manually dispatchable. Text-focused corpus workflows remain available.

In `configs/aurora-s1-lanes-registry.json` the text and code lanes are marked `active` and the other 18 lanes `parked`. A parked lane is unparked one at a time, and only after the previous lane has a measured result. Images, speech or documents are the candidates for the second lane. Phase changes where effort goes; it does not approve any source for training.

## Order of work

1. Build the evaluation sets and baselines for both tracks ([dual-track evaluation](dual-track-evaluation.md)).
2. Count the cleared text the existing sources can supply (`scripts/audit_text_source_volume.py`) and set the Foundation corpus target from that number.
3. Train the SentencePiece tokenizer on the cleared corpus.
4. Practical Track: start with `qwen3-4b`; use `qwen3-0.6b` only if a small pipeline smoke test is needed, and evaluate `smollm3-3b` as the alternative. Review Ministral 3 only after its dedicated loader is tested.
5. Foundation Track: run the matched byte-v1 versus modern comparison, then full training.
6. Choose the second lane from the measured results.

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
- **Track B repositories:** `HF_PRACTICAL_DATASET_REPO=AuroraFoundation/aurora-practical-data` (private instruction dataset with train/validation/test JSONL) and `HF_PRACTICAL_MODEL_REPO=AuroraFoundation/aurora-practical-lora` (private Qwen3-4B-first adapter/checkpoints (with separate per-base adapter paths)).
- **Knowledge Ocean repository:** `HF_KNOWLEDGE_OCEAN_DATASET_REPO=AuroraFoundation/aurora-knowledge-ocean` is a separate private dataset repository used by GitHub Actions to persist cumulative candidate data. It is not the same as either training dataset.
- Keep the tracks' corpus manifests, rights evidence, tokenizer, checkpoints and evaluations separate. Never merge Practical pretrained weights into the Foundation model.

The Foundation notebook treats 1.4B as aspirational and refuses full training until `operational_target_processed_training_tokens` is set from measured cleared-corpus volume. Exact-sample rights/integrity gates remain enforced. The Practical notebook requires its own permissioned, privacy-screened instruction dataset. A shared token does not make candidate data automatically training-approved. Compare both tracks on held-out evaluations; do not claim capability improvements without measured results.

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


## Combined 1.4B-token Foundation corpus: Text + Code together

The Foundation corpus is one combined text-sequence corpus with two active collection lanes:
`text_language` and `code_software`. Neither lane is deferred. The 1.4B target applies to their combined, approved token count; retain separate per-lane document, byte and tokenizer-token accounting so the mixture can be inspected and adjusted from measured data.

The bounded pilot is available as the manual GitHub Actions workflow **AURORA Combined Text + Code Corpus Pilot** (path: `.github/workflows/aurora-text-code-pilot.yml`). Open the repository's Actions tab, select that workflow, choose 100–1,000 records per source, and select **Run workflow**. It builds one combined candidate pack, runs the integrity/licence/lane-volume audit, and uploads a 14-day artifact. It does not upload corpus data to Hugging Face, authorize training, or change model weights. Inspect `build-report.json`, `candidate-manifest.json` and `foundation-text-code-volume.json` before increasing the pilot size. A configured source can fail because of gated access, a changed dataset schema, or an unavailable split; inspect the source-specific error rather than silently substituting a different dataset.

The Hugging Face streaming candidate builder is configured in `configs/aurora-foundation-hf-sources.json` and runs with:

```bash
pip install -e '.[corpus]'
python scripts/build_hf_foundation_corpus.py --max-documents-per-source 1000
```

The cap above is for a pilot only. After checking the source reports, run without the cap to stream the configured sources:

```bash
python scripts/build_hf_foundation_corpus.py
python scripts/audit_text_source_volume.py --candidate-pack data/foundation-hf-candidates --output reports/foundation-text-code-volume.json
```

The builder stores payloads, source IDs, dataset-card links, configured revisions, record indices, hashes, declared licence claims and lane labels. It deduplicates exact payload hashes across both lanes while retaining every source/lane membership in both the manifest and provenance sidecar. The volume audit reports separate unique-payload bytes by lane; a payload represented in both lanes appears in both lane totals, so lane totals overlap and must not be added to estimate unique storage. It does not infer licences, approve rights, assign train/validation/test splits, create rights receipts, or authorize training. Dataset access and availability are not permission to train; inspect upstream terms and component-level provenance, especially for code repositories. Keep unknown or ambiguous sources out of the cleared training set.

The 1.4B count is not established by the candidate-pack byte audit. After human rights and quality review, prepare source-isolated splits, train/version the SentencePiece tokenizer, and compute exact tokens for every approved payload. Only then set `foundation_track.operational_target_processed_training_tokens` to the measured approved corpus volume and update the training configuration. Do not mark the aspirational 1.4B target complete unless the combined approved corpus actually reaches it.
