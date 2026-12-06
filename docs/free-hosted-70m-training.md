# AURORA 70M hosted free-GPU training

## What is implemented

- `aurora/text_pretraining.py`: byte-level next-token trainer for the 70M scalable Transformer.
- `scripts/train_text_pretraining.py`: command-line entry point.
- `notebooks/kaggle_free_gpu_70m.ipynb`: hosted notebook template intended for an available free GPU session.
- Atomic `aurora-70m-latest.pt` and `aurora-70m-best.pt` checkpoints.
- Resume from a previous `aurora-70m-latest.pt` after an interrupted hosted session.
- Train/validation metrics, final test loss, token throughput, device and precision report.
- Fail-closed exact-sample hash and rights-receipt verification before model construction/training.

This trainer uses the existing UTF-8 byte tokenizer (256 token IDs). It is a text-only objective, not multimodal pretraining.

## Free hosted compute plan

The intended first GPU host is a free notebook GPU environment. Kaggle's official notebook documentation describes free GPU accelerators, but availability is limited and may queue; its published session limits and hardware can change. Check the current notebook settings and quota before starting. See the official [Kaggle Notebooks documentation](https://www.kaggle.com/docs/notebooks).

GitHub Actions remains the free CI and CPU test runner, not the main training GPU. GitHub's standard public-repository runners are CPU machines (for example, the standard Ubuntu runner is listed with 4 CPU cores and 16 GB RAM), not a guaranteed free CUDA GPU. See [GitHub-hosted runner specifications](https://docs.github.com/en/actions/reference/runners/github-hosted-runners).

The updated notebook now collects a bounded Wikidata structured-data snapshot, builds a CC0-only candidate corpus, writes exact-hash policy receipts, runs corpus preflight, and then starts the trainer. Enable an available GPU accelerator in notebook settings, restart the session, then run the notebook cells in order. The notebook checks CUDA and stops rather than silently attempting full 70M training on CPU.

A free GPU is not guaranteed to be available at a particular time. No billing
or paid GPU provider is configured by this project. Do not add payment details
or use a paid upgrade to follow this plan.

## Required corpus layout

Keep the corpus in a private notebook dataset or other private storage. Do not
commit raw text or rights documents to this public repository.

```text
aurora-cleared-text-corpus/
  manifest.json
  rights-clearance.json
  samples/
    train-document-001.txt
    validation-document-001.txt
    test-document-001.txt
```

Manifest schema:

```json
{
  "schema_version": 1,
  "purpose": "aurora_text_model_training",
  "corpus_status": "automated_policy_screened_candidate_corpus",
  "samples": [
    {
      "sample_id": "train-document-001",
      "source_id": "publisher-or-source-id",
      "path": "samples/train-document-001.txt",
      "content_sha256": "64-character SHA-256 of the exact file bytes",
      "split": "train",
      "content_origin": "externally_authored",
      "chatgpt_generated": false,
      "training_use": "model_training"
    }
  ]
}
```

Each sample needs a unique ID and source ID. Every source must belong to exactly
one of train, validation or test. All three splits must be non-empty. Each file
must be valid UTF-8 and its exact bytes must match the manifest SHA-256. The
manifest must explicitly identify externally authored material and exclude
ChatGPT-generated material.

The separate rights receipt must use schema version 1, purpose
`aurora_model_training`, and one clearance per sample. Each clearance must
match the exact sample ID, source ID and SHA-256; declare
`approved_for_model_training` and `model_training` scope; and include
permission basis, rights holder/authority, licence or permission reference,
policy identifier, timestamp and HTTPS evidence URLs. In this CC0-only lane,
`reviewed_by` identifies the automated source-policy version, not a person.

**Important:** software checks that the receipt is complete and matches exact
bytes. It cannot authenticate the issuer or independently decide whether the
permission is legally valid. A dataset-card licence or model-generated
agreement is not enough. Missing or uncertain permission blocks training.

## First hosted run

The notebook starts conservatively with:

- 70M model configuration
- 512-byte context (model supports up to 2,048)
- micro-batch 1
- gradient accumulation 32
- 1,000 optimizer steps
- evaluation every 50 steps
- four validation batches per evaluation
- CUDA with BF16 when supported, otherwise CUDA FP16

These are a bounded engineering run, not the final 50M-token target or a claim
of convergence. Measure GPU memory and tokens/second before increasing context
or step count. If CUDA memory runs out, reduce context to 256 or 128 before
changing model width/layers. Keep batch size at 1 initially.

Run locally or on another compatible hosted GPU with:

```bash
python scripts/train_text_pretraining.py \
  --config configs/model-70m.json \
  --manifest /path/to/corpus/manifest.json \
  --corpus-root /path/to/corpus \
  --rights-report /path/to/corpus/rights-clearance.json \
  --output-dir runs/aurora-70m \
  --device cuda --max-steps 1000 --eval-interval 50 \
  --batch-size 1 --block-size 512 --gradient-accumulation 32
```

## Resuming after a hosted session ends

The trainer writes atomic latest and best checkpoints at every evaluation.
Preserve the whole output directory privately. Attach the previous session's
`aurora-70m-latest.pt` to the next notebook session and set
`RESUME_FROM` in the notebook to its mounted path. The model configuration
must match exactly; the trainer refuses incompatible checkpoints.

CLI resume:

```bash
python scripts/train_text_pretraining.py ... \
  --resume-from /path/to/aurora-70m-latest.pt
```

The training report includes the starting step after resume, total steps,
tokens seen in the current run accounting, best validation loss, final test
loss, throughput and device information. Keep prior session reports as well
when assembling a full multi-session training history.

## What the run proves and does not prove

A successful run proves the code performed optimizer updates on the supplied
corpus and recorded held-out losses. It does not prove general intelligence,
factual reliability, broad reasoning, code skill, multimodal ability or
frontier-model performance. The test split is evaluated only after training;
it is never used to select updates. Use independent benchmark suites,
contamination checks and multiple seeds before treating gains as real.

The Kaggle notebook is a template; it does not create a Kaggle account, reserve
a GPU, upload private corpus data or start training automatically. A real run
begins only after the user attaches the private corpus and starts the notebook.


## Corpus preflight before using a free GPU

Before opening a GPU session, validate the private corpus and its exact-sample rights receipts without starting training:

```bash
python scripts/validate_text_corpus.py \
  --manifest /path/to/corpus/manifest.json \
  --corpus-root /path/to/corpus \
  --rights-report /path/to/corpus/rights-clearance.json \
  --output corpus-preflight-report.json
```

The command checks UTF-8 files, exact SHA-256 values, source-isolated train/validation/test splits, and matching rights-receipt fields. It does not instantiate the 70M model, reserve a GPU, or update weights. A successful preflight is not a legal certification: issuer identity and permission still need to be independently established by an authorised rights holder or qualified reviewer.

The trainer now maps each source file from disk and samples windows within individual documents. This avoids concatenating the entire corpus into one in-memory tensor and prevents training windows from crossing artificial document boundaries. Disk-backed mapping reduces eager RAM copies; the operating system may still use RAM for its file cache.


## First CC0-only corpus lane

The first training candidate is deliberately narrow: Wikidata main-namespace structured data, which Wikidata's official copyright policy identifies as CC0. See the [Wikidata copyright policy](https://www.wikidata.org/wiki/Wikidata:Copyright) and the [CC0 deed](https://creativecommons.org/publicdomain/zero/1.0/). This does not include Wikipedia article text, Wikidata discussion-page text, linked media, or external works.

`scripts/build_cc0_wikidata_corpus.py` converts the bounded structured records into separate UTF-8 JSON text samples. It requires an explicit CC0 marker and canonical licence URL, excludes known human entities and selected personal/contact fields, preserves entity source IDs and URLs, hashes the exact generated bytes, and assigns each entity to exactly one train/validation/test split. It creates a matching automated source-policy receipt for each exact sample.

The receipt identifies `AURORA automated CC0 source-policy v1` as the policy check, not a human reviewer. It is **not** a legal certification, does not authenticate every contributor, and does not comprehensively assess privacy, publicity, database or other rights. The conservative personal-data filter is not comprehensive. The pipeline report preserves these limitations rather than calling them solved.

Run the preparation locally with:

```bash
python scripts/collect_wikidata_knowledge.py --output-dir data/cc0-wikidata-intake --max-entities 100 --results-per-topic 10
python scripts/build_cc0_wikidata_corpus.py --input data/cc0-wikidata-intake/wikidata-knowledge.jsonl --output-root data/text-corpus/cc0-wikidata --minimum-samples 12
python scripts/validate_text_corpus.py --manifest data/text-corpus/cc0-wikidata/manifest.json --corpus-root data/text-corpus/cc0-wikidata --rights-report data/text-corpus/cc0-wikidata/rights-clearance.json
```

GitHub Actions also has a bounded corpus-preparation workflow that uploads the candidate corpus and reports as an artifact. It performs preparation and preflight only; it does not run the 70M trainer. The free-GPU notebook performs collection, preparation, preflight and training in the same session.


## Corpus scale audit and artifact reuse

The CC0 corpus workflow now writes corpus-quality-report.json alongside the exact-hash preflight. It reports total byte-token volume, independent source entities, document length distribution, duplicate-content groups, split counts, and how many documents exceed the configured context length. It is a structural/volume audit, not a factuality, privacy, rights, or learning-quality certification.

The Kaggle notebook first looks for an attached dataset at /kaggle/input/aurora-cc0-wikidata-candidate-corpus (or its common nested artifact folders). To reuse the GitHub Actions corpus instead of collecting again:

1. Download the aurora-cc0-wikidata-candidate-corpus artifact from the successful CC0 corpus workflow.
2. Extract it and create a private Kaggle dataset containing the data/cc0-wikidata-corpus folder (including manifest, rights receipt, and samples).
3. Attach that dataset as notebook input. The notebook will detect it and skip collection/build.

The notebook runs the volume audit before training. If the corpus is below 10 MB or has fewer than 100 documents long enough for the chosen context, it refuses the 1,000-step 70M run by default. An explicit ALLOW_SMALL_CORPUS_SMOKE_TEST = True switch permits only a 20-step engineering smoke test; that does not count as meaningful pretraining. The current 440-sample candidate corpus should be treated as a small experiment corpus until the audit proves otherwise.


## Human-readable Wikidata corpus representation

The CC0 builder now emits UTF-8 training text rather than using pretty-printed JSON as the language-model target. Each document contains the entity label and description, aliases, and safely renderable structured statements. Property and linked-entity labels are fetched in shared batches of at most 50 IDs (up to 500 IDs per collection) to avoid a separate lookup for every entity. Deprecated statements are excluded from the rendered training text; the structured sidecar retains the statement rank, qualifiers, and bounded HTTPS reference URLs.

Each sample manifest row stores the text-file SHA-256 and a separate path/hash for its structured metadata sidecar. The corpus quality audit checks both. A reference URL is provenance, not proof that the statement is true. The generated text also explicitly labels Wikidata statements as community-maintained and not independently verified.

This deterministic conversion does not add facts or use another AI model to create training examples. The structured sidecar is for traceability; the text file is the actual byte-token training input.


## Built-in corpus-size guard

The trainer now runs the same structural corpus-quality audit used by the notebook before constructing the model. A corpus below 10 MB or with fewer than 100 documents longer than the selected context is blocked from a normal training run. This avoids presenting a tiny corpus as meaningful 70M pretraining.

For a pipeline-only engineering smoke test, the CLI accepts `--allow-small-corpus-experiment`, but caps the run at 20 optimizer steps and records `small_corpus_experiment: true` plus the quality report in the training report. This switch does not approve data or make a small corpus suitable for learning broad language capability.

Example smoke-test flag:

```bash
python scripts/train_text_pretraining.py ... --allow-small-corpus-experiment --max-steps 20
```
