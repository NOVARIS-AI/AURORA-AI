See [Text Knowledge Ocean inventory](docs/text-knowledge-ocean-inventory.md) for the post-ingestion source, duplicate, rights-state and corpus-readiness report. This report is observational and never approves training.

# AURORA 0.1

**An independent AI-model research project.** AURORA is being developed around its own model architecture, tokenizer, trainable weights, inference runtime, learning systems, and evaluation—not as a frontend that forwards prompts to another AI provider.

> **Current status:** foundation prototype. The first implementation is deliberately small and educational. It proves the end-to-end mechanics of an independently initialised language model; it is not yet a capable general-purpose assistant.

## Principles

- **Own weights:** the baseline model starts from random initialisation and learns only through its own training run.
- **Provider-independent core:** the model and its tests do not call commercial AI APIs.
- **Evidence before claims:** every capability must be measured and documented.
- **Small, reproducible experiments:** configurations, seeds, data provenance, and evaluation results should be recorded.
- **Hybrid learning:** combine traditional model training with software-enabled knowledge acquisition, experience-based learning, and independent evaluation.
- **Capabilities are not weights:** software provides tools and learning environments; algorithms organise tasks and feedback; the model must learn tool-use behaviour through demonstrations, practice, and training.
- **Hardware-aware:** begin with a small CPU-compatible prototype; use temporary free compute only when available and permitted.

## Multimodal reference and dataset map

The repository now catalogues nanoVLM, Prismatic VLMs, Qwen2.5-Omni, MiniCPM-o, Chameleon and The Illustrated Transformer as architecture/learning references, separately from image, video and audio dataset candidates such as LAION, DataComp, OBELICS, InternVid, WebVid, Common Voice, LibriSpeech and AudioSet. See [the multimodal reference and dataset map](docs/multimodal-reference-and-dataset-map.md). These additions are research/catalogue references only: no binary media has been downloaded, no dataset has been approved for training, and source-item rights, privacy and safety gates remain required.


## Frontier capability corpus streaming

A bounded Hugging Face streaming intake now connects configured reasoning, code, dialogue, interleaved image/text, speech and video sources into one provenance-preserving staging manifest. Install `.[corpus]` and run `python scripts/stream_frontier_corpus.py`. The source register is extensible across all capability families. Streaming avoids intentional bulk shard downloads; this first lane stages structured rows and media metadata, not full binary media. See [Frontier Corpus Streaming Intake](docs/frontier-corpus-streaming.md). Staging does not itself approve training or change model weights.

## Multimodal model research

AURORA's multimodal target is based on a documented comparison of public model designs, not guesswork. Read [the model reference study](docs/model-reference-study.md) for the GPT, Gemini, Claude, Llama 4, and Qwen3-Omni comparison and the resulting modular-native shared-backbone decision. The study separates architectural inspiration from actual implementation. A trainable shared multimodal backbone and initial encoder paths for images, audio, video, symbolic sequences, structured data, spatial features, and graphs now exist. Initial objective functions now cover next-token prediction, paired cross-modal contrastive alignment, masked feature reconstruction, temporal ordering, and graph link prediction. Initial output heads also exist for byte tokens, image patches, audio chunks, structured values, spatial vectors, and graph edges. A controlled optimiser-step engine, epoch-level validation/checkpoint loop, source-isolated split validator, exact-hash AAIA dataset reader, safe format-adapter registry, and gated multimodal experiment CLI now exist. The model paths connect to modality-specific starter objectives. These are randomly initialised research components and training primitives, not trained capabilities; no multimodal training run has started. See [the multimodal training engine](docs/multimodal-training-engine.md). See [the multimodal learning objectives](docs/multimodal-learning-objectives.md), [the modality decoder family](docs/modality-decoder-family.md), [the integrated multimodal system](docs/multimodal-system-integration.md), [the dataset loader](docs/aaia-dataset-loader.md), and [the experiment runner](docs/multimodal-experiment-runner.md), and [the first-training checklist](docs/first-training-run-checklist.md). See [the multimodal learning objectives](docs/multimodal-learning-objectives.md).

## Modality-by-modality Knowledge Ocean

The Knowledge Ocean now uses a source registry that enforces one modality per ingestion run. The first active lane is **text**: bounded Wikipedia article intake plus Wikidata structured-knowledge intake, each with source/revision provenance, reference metadata, and independent uncertainty labels. Wiktionary definitions, OpenAlex/Crossref scholarly discovery metadata, version-aware arXiv metadata, Europe PMC biomedical publication metadata, and metadata-only NASA NTRS, NIST Publications and NIH Bookshelf adapters are active. arXiv abstracts/full text are not fetched. Europe PMC metadata discovery is followed by a bounded full-text candidate stage: only exact supported CC0/CC-BY/CC-BY-SA labels with a matching article-XML licence are staged for further review; obvious contact/patient-identifier patterns are quarantined. This is still not training approval. Institutional adapters discover bibliographic metadata only; they do not fetch full text or grant reuse rights. Ingested knowledge is not automatically fact-verified or training-approved. AURORA is guided on what kinds of text to discover rather than handed a fixed corpus: the preserve-first intake triage prioritises provenance-rich explanations, research, definitions and cross-modal captions/transcripts while retaining low-priority and uncertain records. See [guided discovery](docs/knowledge-ocean-guided-discovery.md) and the [intake guidance](configs/knowledge-ocean-intake-guidance.json). The Knowledge Ocean also plans bounded new text searches from cross-modal coverage gaps; see [adaptive discovery](docs/adaptive-knowledge-discovery.md). These are auditable suggestions, not automatic fetch permissions. The text intake also builds a cross-modal reference graph: text records link to relevant future image/audio/video/music and document resources through metadata-only URL references, while preserving source IDs and provenance. No non-text binaries are fetched in this phase. See [the modality source plan](docs/knowledge-ocean-modality-plan.md), [the additional text-source adapter guide](docs/additional-text-source-adapters.md), [the cross-modal linking design](docs/knowledge-ocean-cross-modal-links.md), [the source registry](configs/knowledge-ocean-source-registry.json), and [the Wikipedia intake guide](docs/wikipedia-knowledge-ocean.md).

## Run the 70M model on a free hosted GPU

The repository includes a rights-gated text-pretraining CLI and a Kaggle notebook template for an available free GPU session. Attach a private, exact-hash corpus with matching rights evidence; no raw training corpus is stored in this public repository. Hosted GPU availability is not guaranteed. See [the hosted training guide](docs/free-hosted-70m-training.md) and [the notebook template](notebooks/kaggle_free_gpu_70m.ipynb).


## CC0 corpus preparation and quality audit

The Wikidata candidate-corpus builder now creates readable UTF-8 text from structured statements, resolves property/entity labels in bounded shared API batches, and keeps the original structured record as a separately hashed metadata sidecar. The corpus auditor verifies both training-text hashes and sidecar hashes and reports volume, source diversity, exact duplicates, split coverage and context-length coverage. This is an automated CC0 source-policy screen, not independent legal or privacy certification. The current candidate corpus is not automatically suitable for serious 70M pretraining. See [the hosted training guide](docs/free-hosted-70m-training.md).

## Unified foundation-model training runtime

A single-node, rights-gated trainer for the experimental modern dense candidate is available in `aurora/unified_training.py`, with CLI `scripts/train_modern_foundation.py`. It supports independently tokenized documents, AdamW, warmup/cosine scheduling, gradient accumulation, mixed precision, validation, atomic resumable checkpoints and exact tokenizer/manifest fingerprints. See [the training runtime guide](docs/unified-training-runtime.md). It does not launch training automatically.

## Foundation Data-to-Model Pipeline

The first reproducible preparation lane now connects an already rights-screened text manifest to the modern tokenizer. Run `scripts/prepare_foundation_dataset.py` with an exact-sample rights receipt and versioned SentencePiece model. It validates the existing trainer manifest, preserves source-isolated splits and provenance, counts tokenizer tokens by explicit language/source metadata, records exact duplicates, flags near-duplicates for review, screens supplied evaluation fingerprints, and emits a deterministic dataset fingerprint. See [the foundation data pipeline guide](docs/foundation-data-pipeline.md).

The multilingual/source mixture configuration emits explicit per-sample relative weights and expected-mixture simulation metadata. The modern SentencePiece trainer now consumes those weights for training document selection while keeping validation/test sampling uniform. This is implementation only, not a completed mixture-training experiment. No rights are granted and dataset preparation does not start training. A dedicated GitHub Actions test workflow covers the repository suite.

## Zero-budget dual-track execution plan

AURORA now follows a **text-first dual-track strategy running in parallel**:

- **Foundation Track:** AURORA's own randomly initialized modern 67.1M model, SentencePiece-v1 tokenizer and a 1.4B processed-token target. The byte-v1 model remains available as a matched-compute baseline.
- **Practical Track:** a separate LoRA adapter based on the Apache-2.0 Qwen3-0.6B open-weight model. Its pretrained weights are never merged into the Foundation Track.
- Both tracks prepare data, train/evaluate and progress independently at the same time when free compute is available. They reuse the same read/write Hugging Face token but keep separate private dataset/model repositories and checkpoints.

New multimodal expansion and multimodal training are paused; existing code and artifacts are preserved. The all-lane corpus and foundation-pipeline workflows are no longer push-triggered and remain manually dispatchable. See [the zero-budget plan](docs/zero-budget-dual-track-plan.md), [the Foundation Kaggle notebook](notebooks/kaggle_free_gpu_70m.ipynb), and [the Practical LoRA notebook](notebooks/aurora-practical-lora-kaggle.ipynb). Neither notebook starts training until the user supplies private datasets and the required gates pass.

## Roadmap

Each phase starts only when the previous one passes its test. Nothing trains until the rights audit passes.

0. **Measuring stick.** A fixed, held-out test set (30+ tasks per modality) and rights-clean procedural data generators (rendered shapes, charts, text images, synthetic audio, each with exact captions and answers).
1. **Product track.** Open-weight text, vision-language and speech components behind a router, with SQLite experience memory, retrieval over the Knowledge Ocean and code/maths verification loops. Free hosting is tested first.
2. **Research track.** Rights review, clean corpus, trained tokenizer, matched comparison, then the main from-scratch run. A tiny native-multimodal model on procedural data. One ablation at a time, with ideas taken from published open recipes (SmolLM3, OLMo).
3. **Weight-space experiments, cheapest first.** Checkpoint averaging, adapter merging, a released hypernetwork if one fits, LLM weight editing last.

Rules: no third-party weights in AURORA checkpoints; no claim without a measured result; negative results are documented too.

## Experimental modern Transformer candidate

A second, independently initialized dense architecture candidate now implements RMSNorm, RoPE, grouped-query attention and SwiGLU. Its 67.1M research configuration is separate from the existing 70.4M byte-v1 baseline; it is not pretrained and does not replace the baseline. See [the modern Transformer candidate study](docs/modern-transformer-candidate.md) and `configs/model-modern-70m-research.json`.

## Configurable 70M text backbone

A configurable decoder-only text architecture is now implemented alongside the original tiny baseline. The exact instantiated model has **70,405,120 trainable parameters** (70.4M), with 14 layers, width 640, 10 heads, a 2,048-byte-token context, tied embeddings and a 75M hard parameter ceiling. A regression test pins this exact count. These are randomly initialised parameters until a valid training run updates them. Audit the actual instantiated parameter count with `python scripts/audit_scalable_model.py --config configs/model-70m.json --output runs/scalable-audit/report.json`. This architecture audit is not pretraining and does not establish capability. See [the 70M architecture and compute plan](docs/70m-architecture-plan.md).

## Unified foundation-model research

AURORA's research target is an independently trained unified multimodal foundation model. The versioned research decisions are in [the foundation-model research blueprint](docs/foundation-model-research-blueprint.md) and [research configuration](configs/foundation-model-research.json). The blueprint distinguishes implemented baselines from proposed experiments and trained capabilities.

Tokenizer experiments preserve byte-v1 compatibility while benchmarking optional SentencePiece candidates. Install with `python -m pip install -e ".[tokenization]"`; see [the tokenizer research protocol](docs/tokenizer-research.md). Run `python scripts/benchmark_tokenizers.py --input permitted-sample.txt --output runs/tokenizer/report.json`.

Estimate dense-model compute without launching training: `python scripts/estimate_training_compute.py --parameters 70405120 --tokens-per-parameter 20 --output runs/compute/70m-estimate.json`. This uses a first-order 6ND approximation and is not a hardware benchmark.

## First prototype

The initial baseline is a small decoder-only Transformer with UTF-8 byte tokenisation, causal self-attention, next-byte prediction, local training and generation, and held-out evaluation. It is a research starting point, not a claim of broad knowledge or reasoning ability.

The first reproducible CPU bootstrap workflow is now available: [AURORA First Bootstrap Training](.github/workflows/aurora-bootstrap-training.yml). It trains the independently initialised byte-level model on a tiny original project-authored corpus, validates and tests it, and uploads a checkpoint and report. This is a real small optimisation run, not broad-knowledge pretraining. See [the run guide](docs/first-bootstrap-training.md).

## Quick start

Install PyTorch for your platform, then install the project:

```bash
python -m pip install -e ".[dev]"
```

Train with the tiny configuration:

```bash
python scripts/train.py --config configs/tiny.json --data path/to/permitted_training_text.txt --aaia-gate-report experiments/aaia-learning-gate.json
```

Generate text:

```bash
python scripts/generate.py --checkpoint checkpoints/aurora-0.1.pt --prompt "AURORA is"
```

Start a local terminal chat:

```bash
python scripts/chat.py --checkpoint checkpoints/aurora-0.1.pt
```

See [local chat limitations](docs/local-chat.md) before interpreting its replies.

Evaluate on an independent corpus:

```bash
python scripts/evaluate.py --checkpoint checkpoints/aurora-0.1.pt --data path/to/held_out_text.txt
```

## Intelligence Research Engine

Benchmark a checkpoint against uniform and training-unigram baselines:

```bash
python scripts/research.py run \
  --checkpoint checkpoints/aurora-0.1.pt \
  --train-data path/to/training.txt \
  --eval-data path/to/held-out.txt
```

Create a comparison report:

```bash
python scripts/research.py report
```

See [the research protocol](docs/intelligence-research-engine.md) for methodology and limitations.

## Open dataset discovery and rights-evidence pipeline

The bounded open-data pipeline connects public dataset discovery to the fail-closed evidence assessment. It inspects a very small number of Hugging Face dataset cards and viewer samples, preserves dataset revision and source attribution, routes samples through ADIPE/AAIA staging, and writes a separate report for licence claims, upstream terms, underlying content rights, privacy and provenance:

```bash
python scripts/run_open_data_pipeline.py \
  --max-datasets 3 --sample-rows 1 \
  --search-term "multilingual educational text" \
  --output-dir data/open-data-pipeline
```

Run it manually from [AURORA Open Data Discovery](.github/workflows/open-data-discovery.yml) to upload a short-lived report artifact. No dataset is automatically approved, no bulk corpus is downloaded, and this workflow does not train or change weights. Read [the pipeline guide](docs/open-data-discovery-pipeline.md).

## Knowledge Ocean crawler

AURORA can now crawl explicitly allowlisted public websites into a raw staging area.
Copy `configs/knowledge-ocean-seeds.example.txt` to `configs/knowledge-ocean-seeds.txt`, add reviewed seed URLs, and review each site's terms/licence before crawling:

```bash
python scripts/crawl_knowledge_ocean.py \\
  --seeds configs/knowledge-ocean-seeds.txt \\
  --allow-domain example.org \\
  --max-pages 20 --max-depth 1
```

The crawler stays within the allowlist, checks `robots.txt`, blocks redirects to
unapproved hosts, rate-limits requests, limits page size, and stores source URLs,
timestamps and content hashes. It does not bypass logins, paywalls or access controls.
Raw output remains untrusted and is not a training corpus. A new automatic exposure lane now catalogs permitted public observations without page-by-page human approval, preserves source attribution and disagreement, and labels claims as unverified. Run it after crawling:

```bash
python scripts/build_knowledge_exposure.py \\
  --crawl-manifest data/knowledge-ocean/raw/crawl-manifest.json \\
  --source-profiles configs/knowledge-source-profiles.example.json \\
  --output-dir data/knowledge-ocean/exposure
```

Exposure is not endorsement or permission to train. Obvious personal-data/credential patterns are quarantined from normal retrieval; weight updates still require a separate rights, privacy, safety and evaluation process. See [Automatic Knowledge Exposure](docs/automatic-knowledge-exposure.md) and [Knowledge Ocean crawler](docs/knowledge-ocean-crawler.md).
 
The crawl output can now flow directly into ADIPE. Each page is persisted as a hash-named UTF-8 artifact with a relative path in the crawl manifest. Convert it into a provenance-preserving multimodal manifest, then generate AAIA review candidates:

```bash
python scripts/prepare_ocean_adipe_manifest.py \
  --crawl-manifest data/knowledge-ocean/raw/crawl-manifest.json \
  --output-manifest data/multimodal/ocean-manifest.json

python scripts/prepare_data_intelligence.py \
  --manifest data/multimodal/ocean-manifest.json \
  --staging-root data/knowledge-ocean/raw \
  --review-pack data/multimodal/ocean-aaia-candidates.json \
  --report data/multimodal/ocean-data-report.json
```

This bridge preserves source URL, publisher host, title, fetch time and crawl depth. Crawling permission is not training permission; every source remains unapproved until independent rights and quality review and AAIA approval. See [Knowledge Ocean → ADIPE integration](docs/knowledge-ocean-to-adipe.md).


## Universal AAIA learning gate
Software capabilities and tool traces also have an AAIA-gated staging registry. Register an artifact only after the exact code hash and test-report hash have been approved:

```bash
python scripts/register_software_capability.py \
  --artifact capabilities/local_search.py \
  --test-report reports/local_search-tests.json \
  --aaia-gate-report experiments/software-aaia-gate.json \
  --capability-id local-search --version 1.0 \
  --description "Read-only local document search"
```

The result is staged, not deployed; it does not execute code or grant permissions. Knowledge River now requires an AAIA receipt for every selected knowledge source:

```bash
python scripts/process_knowledge_river.py \
  --registry data/manifest.jsonl \
  --aaia-gate-report experiments/knowledge-aaia-gate.json \
  --output knowledge/river-bundle.json
```

See [Software Capability Registry](docs/software-capability-registry.md).


AURORA's governing rule is that **all candidates proposed for model-weight updates must pass the appropriate AAIA and training controls**. Broad exposure and source-attributed retrieval do not require page-by-page approval; promotion into a training corpus does. This includes traditional pretraining/fine-tuning data and software capabilities, connectors, tool traces, generated knowledge and experiment outcomes. The common gate requires provenance, hashes, permission evidence, privacy/safety/quality review, human approval and independent evaluation planning; software also needs tests and least-privilege review.

The gate is implemented in `aurora/learning_gate.py` and is now required by both foundation pretraining and supervised chat fine-tuning. Each report must approve the exact SHA-256 of the training file. Run it on a JSON file containing a top-level `candidates` array:

```bash
python scripts/run_learning_gate.py \
  --input data/learning-candidates.json \
  --output experiments/aaia-learning-gate.json
```

An approval means eligible for a separate controlled workflow—not automatic ingestion, tool installation, code execution or weight updates. See [AAIA Universal Learning Gate](docs/aaia-universal-learning-gate.md).

## Adaptive Intelligence Algorithm

AURORA's adaptive research subsystem identifies measured capability gaps, validates new learning-strategy proposals, compares controlled experiments, and creates review-gated self-improvement hypotheses. It supports open-ended strategy descriptions without executing arbitrary generated code:

```bash
python scripts/run_adaptive_review.py \
  --evaluations data/capability-evaluations.json \
  --output experiments/adaptive-review.json \
  --minimum-observations 2 \
  --failure-threshold 0.5
```

The review can now feed a bounded experiment planner that proposes competing interventions, fixed metrics, sample requirements, seeds and resource limits:

```bash
python scripts/plan_adaptive_experiments.py \\
  --review-report experiments/adaptive-review.json \\
  --output experiments/adaptive-plan.json \\
  --max-experiments 6
```

Plans are proposals only: they do not execute training or promote checkpoints. See the [Adaptive Intelligence Algorithm guide](docs/adaptive-intelligence-algorithm.md) and [Adaptive Experiment Generation guide](docs/adaptive-experiment-generation.md).

## Architecture Laboratory

Run controlled width/depth experiments using the documented protocol in [the Architecture Laboratory guide](docs/architecture-lab.md). Remember that equal steps and batch sizes do not imply equal compute.

## Supervised chat fine-tuning

After pretraining a base checkpoint, fine-tune AURORA on a rights-cleared JSONL conversation dataset. The training objective scores assistant response bytes while masking user/prompt bytes:

```bash
python scripts/finetune_chat.py \
  --base-checkpoint checkpoints/aurora-0.1.pt \
  --train-data data/chat-train.jsonl \
  --eval-data data/chat-validation.jsonl \
  --aaia-gate-report experiments/chat-aaia-gate.json \
  --steps 1000 \
  --data-source "documented dataset source" \
  --data-license "exact licence" \
  --data-permission "permission basis"
```

See [the chat fine-tuning guide](docs/chat-finetuning.md) for the JSONL format, validation rules and limitations. Small toy datasets are smoke tests, not evidence of general dialogue competence. Fine-tuning rejects exact complete-conversation overlap between training and validation files; this does not detect paraphrase or partial-message leakage.

## Hybrid training and autonomous learning

AURORA's research direction integrates four connected processes:

1. **Traditional training:** establish and improve AURORA's own neural-network weights through pretraining and fine-tuning.
2. **Software-enabled learning:** provide controlled internet research, document, data and task tools, with demonstrations and feedback that teach the model how to use them.
3. **Knowledge Ocean → Knowledge River:** acquire permitted raw information, then normalise, group, deduplicate, extract claims, compare evidence, verify, and label uncertainty. Preserve source provenance and disagreements.
4. **Experience-to-training loop:** turn approved demonstrations and verified material into versioned training datasets, train candidate checkpoints, and evaluate for genuine improvements and regressions.

The software environment provides capabilities; algorithms organise the learning process; AURORA's model must learn the behaviours. Tool access and retrieval do not automatically change model weights. Only an explicit training run does that. Raw internet material is never automatically trusted or automatically fed into training.

Read the [hybrid training and autonomous learning architecture](docs/hybrid-training-and-autonomous-learning.md) and the [software integration roadmap](docs/software-integration-and-agent-roadmap.md). The separate [software capability training track](docs/software-capability-training.md) defines how we build and test the tools, create safe practice tasks, and later turn approved demonstrations into model training data. Its [curriculum template](configs/software-capability-curriculum.example.json) is a specification, not a claim that every connector is already implemented. The automatic Knowledge Ocean exposure ledger is implemented as a first-stage pipeline; semantic fact verification, contradiction reasoning, large-scale source discovery and continual weight learning remain research work.

## Dataset audit and registry

Audit a UTF-8 corpus before considering it for training:

```bash
python scripts/audit_dataset.py --data data/example.txt
```

Register it with its source, exact licence, permission basis, intended use, and split:

```bash
python scripts/register_dataset.py \
  --data data/example.txt \
  --source "Publisher or exact source" \
  --license "Exact licence identifier" \
  --permission "Documented permission basis" \
  --intended-use "Foundation-model pretraining" \
  --split train
```

The registry rejects incomplete provenance and duplicate exact content hashes across all splits. Records still require human rights review; the tool does not verify legal permission. See [the dataset registry guide](docs/dataset-registry.md).

## Knowledge River

Process registered knowledge-split datasets into a source-linked JSON bundle:

```bash
python scripts/process_knowledge_river.py \
  --registry data/manifest.jsonl \
  --output knowledge/river-bundle.json
```

The first pipeline normalises text, segments paragraphs, links exact duplicates,
groups shared keywords, and extracts sentence candidates. All candidates remain
unverified. It does not browse the web, prove facts, or train the model. See
[the Knowledge River guide](docs/knowledge-river.md).

## Multimodal architecture (research target)

AURORA's long-term target covers text and documents, code, mathematics, tables, images, audio, speech, music, video, scientific and biological data, time series/sensors, geospatial information, graphs, 3D/spatial representations, robotics/action data, and tool-interaction traces. The repository now contains an early shared multimodal backbone and encoder scaffolds for several feature families, but not complete modality pipelines or trained competence.

See [the multimodal architecture plan](docs/multimodal-architecture.md). The new `aurora/modalities.py` validates modality-specific sample metadata and requires exact-hash AAIA approval before a staged sample can be treated as learning-eligible. It does not decode every media format or start training. Dedicated loaders, decoders, task heads, AAIA-bound batching, and held-out evaluation remain to be built.

## Multimodal staging intake

Use `python scripts/prepare_multimodal_batch.py --manifest PATH --staging-root DIR --aaia-report PATH --output PATH` to verify staged sample hashes, basic text/JSON/CSV structure, safe relative paths, and exact-hash AAIA approval. See [the intake guide](docs/multimodal-intake.md). This stages samples for modality adapters; it does not decode binary media or start training.

## Repository map

- `aurora/`: model, tokenizer, data, evaluation and research primitives.
- `scripts/`: training, generation, evaluation, research and local chat commands.
- `configs/`: versioned training and architecture experiment configurations.
- `tests/`: automated correctness checks.
- `docs/`: architecture, research methodology, hybrid learning design and capability roadmap.
- Local datasets, checkpoints and experiment outputs are excluded from Git where appropriate.

## Data and safety

Use datasets with clear licences and provenance. Do not upload private, personal, copyrighted, or otherwise restricted data without the necessary rights and safeguards. Respect website access rules, privacy, and usage terms. Never commit credentials. Keep large datasets and checkpoints outside ordinary Git history. Preserve independent evaluation data and never promote a candidate checkpoint based only on training loss.

## Roadmap

1. Stabilise and verify the reproducible model, training, inference and local-chat foundations.
2. Run end-to-end smoke tests, enforce conversation-level fine-tuning split integrity, validate checkpoint reloads, and benchmark tokenizer candidates ([tokenizer research protocol](docs/tokenizer-research.md)).
3. Continue rigorous held-out evaluation and architecture experiments.
4. Define the least-privilege software tool protocol and read-only research prototype.
5. Build provenance-preserving Knowledge Ocean intake and Knowledge River processing.
6. Build a verified experience-to-training-data pipeline.
7. Add retrieval/memory and continual-learning experiments as separately evaluated subsystems.
8. Optimise training and inference for available hardware.


## AI-provider-assisted review

AURORA can compare structured assessments from multiple external AI providers
without treating provider agreement as proof. The current provider-neutral
review engine validates imported JSONL assessments, preserves disagreement,
tracks cited source IDs, and keeps all claims unverified:

```bash
python scripts/compare_provider_reviews.py \
  --input data/provider-reviews.jsonl \
  --output knowledge/provider-review.json \
  --minimum-providers 2
```

Provider API adapters are not connected yet; the current engine needs no API
keys and does not make network calls. See
[the provider-assisted verification design](docs/provider-assisted-verification.md).

## First training readiness

Run `python scripts/prepare_training.py --data path/to/reviewed-corpus.txt --source "publisher and source" --license "exact licence" --permission "documented permission basis" --confirm-rights-reviewed` before the first real training experiment. This creates a readiness report; it does not train the model. See [First Training Readiness Gate](docs/first-training-readiness.md).

## Training curriculum, data policy, and compute

AURORA's multi-stage training plan is documented in [Training Curriculum](docs/training-curriculum.md), with source governance in [Dataset Source Policy](docs/dataset-source-policy.md) and hardware limits in [Compute and Scaling Strategy](docs/compute-and-scaling.md). Pretraining comes first; instruction fine-tuning, tool-use learning, preference/outcome optimisation, and multimodal research are later stages with explicit readiness gates. Only the small text baseline and existing chat fine-tuning path are implemented today.

## Dataset Curation Engine

After registering permitted local text sources, curate and preserve their provenance without silently approving training use:

```bash
python scripts/curate_dataset.py \\
  --registry data/manifest.jsonl \\
  --output-dir data/curated \\
  --splits train,validation,test
```

The engine verifies registered source hashes, normalises paragraph documents, removes exact duplicates within each split, blocks exact document overlap across selected splits, and writes per-split text plus provenance manifests. It does not download web data, verify facts, classify language/domain, grant rights clearance, or mark data training-eligible. See [Dataset Curation Engine v1](docs/dataset-curation-engine.md).

## Dataset Quality and Classification Engine

After curation, analyse each split manifest without deleting or approving any documents:

```bash
python scripts/analyse_dataset_quality.py \\
  --manifest data/curated/train.manifest.jsonl \\
  --output data/curated/train-quality.json
```

This first version reports conservative language candidates, keyword-based domain candidates and explainable text-quality flags. These are heuristic review signals—not fact checks, safety clearance, legal approval or training eligibility. See [Dataset Quality Engine v1](docs/dataset-quality-engine.md).

## Dataset Mixture and Training Preparation

After curation and quality analysis, record a human review decision for each source hash before it can enter a foundation-training mixture:

```bash
python scripts/review_dataset.py \
  --registry data/manifest.jsonl \
  --ledger data/review-ledger.jsonl \
  --dataset-sha256 EXACT_REGISTERED_SOURCE_SHA256 \
  --reviewer "Reviewer name or role" \
  --review-basis "Exact licence and permission checks performed" \
  --decision approved
```

Then create a mixture config from `configs/training-mixture.example.json` and run:

```bash
python scripts/build_training_mixture.py \
  --registry data/manifest.jsonl \
  --train-manifest data/curated/train.manifest.jsonl \
  --quality-report data/curated/train-quality.json \
  --review-ledger data/review-ledger.jsonl \
  --config configs/training-mixture.json \
  --output-dir data/training-mixture
```

The engine uses train-split sources only, requires the latest source-hash-bound human review decision, allocates a deterministic weighted sample without replacement, and writes a text corpus plus provenance manifest and report. A review record is an operator attestation, not legal certification. A successful result is `prepared_not_trained`: no checkpoint has been created and no model training has started. See [Dataset Mixture and Training Preparation v1](docs/dataset-mixture-and-training-preparation.md).

## First Foundation Experiment

Once a reviewed training mixture and a separate held-out test corpus exist, run the guarded first-experiment preflight:

```bash
python scripts/run_first_experiment.py \
  --mixture-report data/training-mixture/mixture-report.json \
  --registry data/manifest.jsonl \
  --review-ledger data/review-ledger.jsonl \
  --config configs/tiny.json \
  --test-data path/to/independent-test-corpus.txt
```

This rechecks mixture hashes, source registrations, current human approvals, provenance, train-only manifest rows, model configuration and that the independent test file is registered under the test split. It does not train.

Only when the readiness report passes should an operator explicitly add `--launch` (and optionally `--steps 1000`) to train AURORA's own weights and evaluate on the independent test corpus. Outputs remain local and must not be committed. The first run is a small byte-level engineering baseline, not proof of assistant capability or general intelligence. See [First Foundation Experiment](docs/first-foundation-experiment.md).

## First foundation dataset intake

See [the first dataset intake guide](docs/first-dataset-intake.md) for the exact training objective, acceptable source categories, provenance checklist, and steps required before the first real weight update. No real training or test corpus is currently bundled; training remains gated until both are supplied and reviewed.

## First foundation data source assessment

The [first foundation source assessment](docs/first-foundation-source-assessment.md) compares candidate source categories and explains why none is automatically approved. The [intake plan template](configs/first-dataset-intake.example.json) records the required provenance fields; it intentionally contains no pre-approved datasets.

## Data Intelligence & Preparation Engine (ADIPE)

ADIPE audits curated multimodal staging manifests, verifies each artifact's exact SHA-256, detects exact-byte duplicates, groups samples by source, and creates an unapproved human-review pack for AAIA:

```bash
python scripts/prepare_data_intelligence.py \
  --manifest data/multimodal/manifest.json \
  --staging-root data/multimodal/staging \
  --review-pack data/multimodal/aaia-candidates.json \
  --report data/multimodal/data-intelligence-report.json
```

Every generated candidate proceeds to automated evidence, rights, privacy, safety and quality checks; unresolved rights or safety evidence blocks training. ADIPE does not itself prove truth, decode media, assign final splits, or start training. See [ADIPE documentation](docs/data-intelligence-preparation-engine.md) and [the example manifest](configs/data-intelligence-manifest.example.json).


## Bounded dataset discovery → ADIPE → AAIA

Discover public dataset cards and inspect a tiny bounded sample without downloading
entire corpora:

    python scripts/run_dataset_discovery.py --max-datasets 4 --sample-rows 3

This records dataset revisions/cards, viewer splits and sample provenance; quarantines
obvious email/phone/credential patterns; preserves claims as separate unverified
observations; and routes staged samples through ADIPE and the universal AAIA gate.
The resulting AAIA report is a pre-review assessment, not training approval. No
dataset is automatically approved and no training starts. See
[Bounded Dataset Discovery](docs/bounded-dataset-discovery.md). To run this bounded discovery on GitHub-hosted compute without setting up Python locally, use the manually triggered [GitHub Actions workflow](docs/running-dataset-discovery-on-github-actions.md). It prints aggregate results only and does not publish raw samples.


## AAIA-gated multimodal training workflow

A manual GitHub Actions workflow now runs the multimodal experiment preflight on hosted CPU compute and can launch training only when explicitly selected. It requires an exact-hash AAIA-approved manifest, intake report, source-isolated split file and staged files. The default is preflight only. The first dataset-discovery run did not produce training-approved data, so it is not yet eligible for a real training launch. See [the multimodal training workflow guide](docs/aurora-multimodal-training-workflow.md).


## AAIA evidence ledger and claim verification

AAIA now has an evidence-led claim review module that records supporting, refuting and contextualising evidence separately, checks declared source independence groups, and flags contested or insufficiently supported claims. Its outputs remain explicitly unverified and never grant training approval. The evidence ledger compares structured evidence records but does not fetch sources or authenticate publishers. See the [AI-powered Knowledge Lobby](docs/ai-powered-knowledge-lobby.md) and [end-to-end lobby pipeline](docs/ai-powered-knowledge-lobby-pipeline.md) for provider-backed investigation. See [AAIA Evidence Ledger](docs/aaia-evidence-ledger.md).


## Local AI Knowledge Lobby reviewer

AURORA now includes a local-model reviewer for source-attributed Knowledge Lobby claims. It accepts only loopback endpoints, so it cannot send Lobby text to a hosted AI provider. It needs a local OpenAI-compatible model server already running on the user's device and does not download model weights automatically.

```bash
python scripts/review_lobby_local.py \
  --lobby data/knowledge-ocean/knowledge-lobby.json \
  --output data/knowledge-ocean/local-review.json \
  --model YOUR_INSTALLED_LOCAL_MODEL
```

The reviewer validates that cited source IDs exist and every quotation occurs exactly in the staged source text. It sends the originating source first plus a bounded set of other Lobby sources so the model can consider possible counterevidence. Its verdict remains provisional and unverified. It never grants training eligibility, and no ChatGPT output or assessment is used as AURORA training material. See [Local Knowledge Lobby Review](docs/local-knowledge-lobby.md).

The former hosted-provider Knowledge Lobby workflow has been removed. The older provider adapter code is retained for compatibility/testing, but it is not part of the active workflow. Remove any obsolete `GROQ_API_KEY` repository secret; do not paste credentials into chat or commit them.

## Automated learning boundary

The local AI reviewer assesses evidence; it does not determine copyright permission, privacy clearance, or training eligibility. AURORA must fail closed when rights or safety evidence is missing. The existing universal AAIA gate checks submitted evidence fields and exact hashes, but those checks do not independently authenticate a licence or prove a permission claim. The older dataset-registration and mixture workflows still include operator attestations; they are not a fully autonomous rights-verification system. No Lobby assessment automatically enters a training corpus.


## Open-data discovery and rights preflight

The bounded discovery pipeline can now be joined to the fail-closed open-data evidence policy:

```bash
python scripts/build_discovery_rights_report.py \
  --discovery data/dataset-discovery/dataset-discovery.json \
  --output data/dataset-discovery/open-data-eligibility.json
```

The bridge pins each dataset ID and discovered revision, records the dataset-card licence only as an unverified claim, and blocks missing upstream-terms, underlying-content-rights, privacy and provenance evidence. Supplying a complete evidence record still does not grant legal clearance or training eligibility. Run the manual **AURORA Open Data Discovery and Rights Preflight** workflow to discover a small number of public dataset samples and publish aggregate/catalogue reports without uploading staged raw sample text. See [the open-data discovery and rights preflight guide](docs/open-data-discovery-and-rights-preflight.md).


## Adaptive multi-source Knowledge Ocean

The text Knowledge Ocean now uses coverage-gap query suggestions to drive bounded searches across the active Wikipedia and Wiktionary adapters, plus metadata-only OpenAlex and Crossref discovery. New records are merged into the cross-modal reference graph and intake triage. The executor uses only registry-approved text adapters; it does not fetch arbitrary URLs or download non-text binaries. All new material remains unverified and training-ineligible pending separate rights and evidence checks. See [Adaptive Multi-Source Text Discovery](docs/adaptive-multi-source-text-discovery.md).


The active text-source registry also includes bounded metadata discovery for NASA NTRS, NIST Publications and NCBI Bookshelf. These adapters collect catalogue records only; they do not fetch full-text publications or grant training rights. See [additional text-source adapters](docs/additional-text-source-adapters.md).


## First 70M text-training lane

A bounded CC0-only Wikidata corpus builder is available at `aurora/cc0_wikidata_corpus.py` and `scripts/build_cc0_wikidata_corpus.py`. It preserves exact hashes and source-isolated splits, applies conservative human/contact-data filters, and emits an automated source-policy receipt whose limitations are explicitly recorded. See [the 70M hosted training guide](docs/free-hosted-70m-training.md) and the [GPU notebook](notebooks/kaggle_free_gpu_70m.ipynb). The corpus-preparation workflow validates and uploads a candidate corpus; actual GPU training runs only when the notebook is executed in an eligible GPU session.


## Reference-model integration

AURORA selectively adapts ideas and components from established research implementations while retaining its own trainable foundation model. The current integration plan and machine-readable registry are [here](docs/reference-model-integration-plan.md) and [here](configs/reference-models.json). The first wave includes optional Qwen3-Omni loading, a V-JEPA 2 video feature adapter, and a general Hugging Face sequence-feature adapter for compatible text, image, audio, speech, and music encoders. The general adapter uses each checkpoint's native processor and requires sequence hidden states; it does not claim universal checkpoint compatibility or native media generation. AURORA also has a JEPA-style latent prediction objective with stop-gradient target representations. These are research integrations and interfaces, not trained AURORA capabilities. No third-party weights have been downloaded, no live checkpoint inference has been verified, and no upstream repository has yet been forked.

## Expanded modality encoders

The trainable encoder baselines now include images, audio/speech, video, scientific sensor sequences, graph/network structures, and 3D point clouds. Graph inputs use directed message passing; 3D inputs preserve declared coordinate frames and units. These encoders share the `EncodedModality` interface but remain research baselines—not trained perception capabilities or native generators. See [the integration plan](docs/reference-model-integration-plan.md) for boundaries and next steps.

## Experimental predictive-video training

The JEPA-inspired video representation experiment now has a reusable PyTorch training/evaluation runtime in `aurora/predictive_video_training.py`, including gradient accumulation, validation, and atomic checkpoints. See [`docs/predictive-video-training.md`](docs/predictive-video-training.md) for the batch contract and limitations. This is not yet a trained video model or multimodal foundation-model pretraining.


## Joint multimodal training lane

AURORA now includes an open-world paired-modality alignment trainer in `aurora/joint_multimodal_training.py`. It accepts any two or more registered modality encoders through the shared `EncodedModality` contract, with tests and a documented data contract. This is an experimental cross-modal alignment component, not complete multimodal foundation-model pretraining or a claim of universal generation. See [joint multimodal training](docs/joint-multimodal-training.md).


## Unified multi-objective learning

`aurora/objective_mixer.py` composes losses emitted by available task heads, with per-objective weights, epoch warmup, sparse task batches, and finite-value validation. This is a shared optimization primitive, not a claim that all modality-specific heads or datasets are already implemented. See [multi-objective training](docs/multi-objective-training.md).


## Unified multi-objective task training

`aurora/multi_objective_training.py` connects registered task heads to the objective mixer under one optimizer, supports sparse task batches, gradient accumulation, validation, per-task metrics, and atomic checkpoints. It is an execution layer for implemented task heads, not a claim that every modality pathway exists. See [unified multi-objective training](docs/unified-multi-objective-training.md).

## Frontier-capability corpus coverage

AURORA's Knowledge Ocean is intended to cover **all capability families together**, not a single selected corpus: multilingual knowledge, verifiable reasoning, code and software engineering, tool/API use, browser/computer interaction, long-context retrieval, privacy-safe memory tasks, interleaved image/document understanding, audio/speech/music, video/temporal learning, scientific and structured domains, robotics/action simulation, and real-time streaming interaction. See the [frontier-capability corpus blueprint](docs/frontier-capability-corpus-blueprint.md) and its [machine-readable coverage register](configs/frontier-capability-corpus.json). These are research coverage plans and dataset discovery leads; they do not imply that every named dataset is ingested, rights-cleared, or approved for training. Architecture/system work (test-time compute, agent controller, persistent memory runtime, full-duplex serving and MoE routing) is tracked separately from corpus collection.
