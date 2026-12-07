# AURORA Frontier-Capability Corpus Blueprint

**Decision:** AURORA's Knowledge Ocean is a comprehensive, globally scoped, open-world corpus programme. It must cover foundational knowledge and the training/evaluation evidence for frontier capabilities together. We do not select one capability corpus and omit the rest.

This blueprint extends the existing modality-by-modality Knowledge Ocean. It is a coverage and engineering specification, not a declaration that any listed dataset is cleared, ingested, or currently training AURORA.

## 1. One corpus ecosystem, multiple connected lanes

The corpus is organised by both **content domain** and **learned capability**. Each record may belong to multiple task families while retaining one canonical source record, immutable provenance, rights status, privacy status, quality labels, and split assignment. Avoid duplicating the same underlying content just to populate several lanes.

Coverage is open-ended and includes all languages, regions, disciplines, formal and informal learning, trades, community knowledge, scientific and technical work, arts, culture, and emerging fields. No national curriculum or fixed subject list defines the boundary.

### Capability families that must be covered

| Family | Training evidence to collect | Evaluation / feedback |
|---|---|---|
| General knowledge and language | Multilingual text, books and educational resources with provenance; dialogue and explanation examples | Factuality, citation fidelity, multilingual and cross-cultural coverage |
| Reasoning and verification | Math proofs, worked solutions, logic, scientific derivations, planning constraints, counterexamples, answer-checking examples | Exact-answer checks, symbolic/numeric verifiers, proof checking, calibrated uncertainty |
| Coding and software engineering | Licensed source code, docs, tests, issues, patches, code review, repository histories and build logs | Sandboxed unit/integration tests, SWE-style issue resolution, security and regression checks |
| Tool and API use | Function schemas, API docs, valid/invalid calls, multi-step tool trajectories, tool outputs and recovery examples | Deterministic mock APIs, schema validation, task completion and side-effect audits |
| Browser and computer interaction | Screen recordings/screenshots where permitted, DOM/accessibility trees, UI state, action traces, form workflows and error recovery | Reproducible browser/desktop sandboxes, success criteria, permission and safety checks |
| Long-context understanding | Long books, repositories, multi-document bundles, transcripts and interleaved documents with stable boundaries | Needle retrieval, multi-hop evidence, long-range consistency, position robustness |
| Memory and retrieval | Entity-linked notes, temporal updates, contradictions, source-linked summaries, retrieval queries and forgetting/expiry labels | Recall precision, stale-memory detection, provenance, privacy and deletion tests |
| Image and document understanding | Images, diagrams, charts, OCR, page layout, tables, image-text and document sequences | Grounded QA, OCR/layout metrics, chart/table extraction and hallucination checks |
| Audio, speech and music | Multilingual speech, conversational audio, environmental sound, music, symbolic scores, transcripts, diarisation only where justified, prosody and timestamps | WER/CER, audio event metrics, speech naturalness, music structure and temporal alignment |
| Video and temporal understanding | Video, frame sequences, timestamped audio/transcripts, action/event labels, scene transitions and temporal relations | Temporal localization, ordering, causal prediction, audio-video synchronization |
| Scientific and structured domains | Tables, equations, units, lab/instrument data, simulations, biological sequences, graphs, geospatial and 3D records | Domain-specific validators, dimensional checks, sequence/graph validity, simulation agreement |
| Robotics, action and control | Safe simulated observations/actions, state transitions, trajectories and outcome labels | Offline simulation, bounded control tasks, safety constraints and reproducibility |
| Real-time interaction | Chunked streaming audio/video, timestamps, partial hypotheses, turn-taking, interruption and barge-in events | End-to-end latency distributions, streaming quality, interruption recovery and synchronization |

The list is intentionally extensible. Add new families through schema-compatible registry entries rather than assuming these rows exhaust intelligence.

## 2. Named candidate datasets and references

These are discovery leads from the research plan, not automatic ingestion approvals:

- **Reasoning:** OpenR1, OpenThoughts, NuminaMath, MATH, GSM-style arithmetic sets, theorem/proof libraries, scientific QA and verifiable synthetic tasks. Prefer checkable answers, executable verifiers and proof objects. Do not make hidden chain-of-thought dumps a required target; train useful explanations, concise rationales, intermediate artifacts when appropriate, and externally verifiable results.
- **Code:** The Stack v2, permissively licensed Git repositories, CodeSearchNet-style resources, SWE-bench tasks, commit/patch histories, official language/library documentation, and build/test traces. Review every exact release, repository licence, file licence, secrets, personal data and benchmark contamination.
- **Tool/API and agents:** ToolBench, APIBench/Gorilla, function-calling datasets, API documentation, and carefully constructed AURORA-owned tool tasks. Preserve schemas, tool versions, observation/action/result sequence, errors, retries and final state.
- **GUI/browser:** OSWorld, Mind2Web, SeeClick, browser interaction datasets and accessibility-tree tasks. Inspect dataset terms, screenshot privacy, website terms, and whether recordings contain credentials or personal information.
- **Long context:** Long-Data-Collections, ProLong, books and long-document collections with suitable rights, repository snapshots, multi-paper bundles and long audio/video transcripts. Create synthetic retrieval tasks only with traceable source spans and held-out templates.
- **Interleaved image/text:** OBELICS, MINT-1T, selected DataComp subsets and appropriately licensed document/image collections. Preserve document order, image references, layout and source identity.
- **Video/audio:** FineVideo, InternVid, video-language corpora, Emilia, Common Voice, LibriSpeech and environmental-audio resources such as AudioSet. Verify exact release terms and underlying media rights; retain temporal alignment.
- **Multilingual coverage:** Common Voice language releases (including Hausa, Igbo and Yoruba when available), FLORES-style evaluation, licensed parallel corpora, language-specific educational and community sources. Do not treat three languages as sufficient coverage of Nigeria or the world.
- **Memory/retrieval:** Build privacy-safe synthetic temporal knowledge graphs, document-grounded retrieval sets, entity resolution and update/contradiction tasks. Use real personal data only with a lawful, explicit, minimal and purpose-limited basis; do not ingest private user conversations by default.

Dataset names and versions change. The machine-readable register records the candidate family, intended use, and review gates. Before any ingestion, check the current official card, exact release, licence, terms, privacy, safety, provenance and permitted use.

## 3. Training stages and how corpora connect

1. **Pretraining:** broad multilingual text, code, images, audio, video and structured data with modality-aware objectives. Text-only sequencing may be used for engineering, but the destination remains a unified multimodal model.
2. **Mid-training / capability coverage:** longer contexts, domain-specific scientific and technical content, temporal media, interleaved documents, structured modalities and cross-modal alignment.
3. **Supervised post-training:** verified reasoning tasks, explanations, coding patches, tool/API calls, GUI/browser trajectories, memory retrieval and multimodal instruction following.
4. **Preference and reinforcement learning:** environments with measurable outcomes—math/code verifiers, sandboxed tools, browser tasks and safe simulations. Use explicit reward definitions, held-out tests, reward-hacking checks and human review where appropriate.
5. **Evaluation and curriculum refresh:** source-isolated and contamination-resistant benchmarks, balanced language/domain coverage, failure analysis, and controlled reweighting based on measured gaps.

Mixture weights are experimental hypotheses, not permanent truths. Keep validation/test distributions separate from training mixture optimisation. Record every mixture, source hash, licence decision, tokenizer version, sampling policy and evaluation result.

## 4. What is not a corpus

Some frontier features require architecture and systems work in addition to data:

- **System-2-style test-time reasoning:** needs inference-time search/compute budgets, verifier interfaces, scratch-state management and training on outcome-checked tasks. Collecting reasoning traces alone does not create reliable reasoning.
- **Autonomous agency and computer use:** needs a planner/controller, tool protocol, permissions, sandbox, observation/action loop, checkpoints, recovery, and human approval for consequential actions. Trajectory data teaches policies but does not itself provide safe execution.
- **Massive context and memory:** needs efficient attention/sequence architecture, retrieval/indexing, memory write/update/expiry policy and privacy controls. Training on long sequences does not create persistent cross-session memory by itself.
- **Real-time duplex interaction:** needs streaming encoders/decoders, chunk-level alignment, low-latency serving, interruption handling and full-duplex audio scheduling. Dataset hours do not guarantee sub-second latency.
- **Mixture-of-Experts:** is an architecture and routing/training decision, not a dataset. It needs expert-routing objectives, load balancing, capacity management, distributed training and comparisons against dense baselines. Do not assume expert labels map neatly to disciplines or languages.

These capabilities must be developed in the existing AURORA foundation-model roadmap, not by replacing the foundation model with a collection of unrelated hosted models.

## 5. Common record contract and safety gates

Every candidate item should carry, where applicable:

- stable source and item IDs; canonical URL or archive reference; retrieval timestamp and immutable version/hash;
- content type, modality, language, subject/domain, task family and sequence boundaries;
- creator/publisher and provenance chain; licence identifier, exact terms URL, attribution/share-alike obligations and item-level rights evidence;
- privacy/personal-data assessment, consent or lawful-basis evidence where required, sensitive-content classification and quarantine state;
- quality/authority assessment, uncertainty, duplicate/near-duplicate cluster and known contamination links;
- train/validation/test assignment by source/entity/time where suitable; benchmark exclusion flags;
- transformations, preprocessing code/version, alignment/timestamp mapping and all parent-record IDs.

Use explicit states such as `discovered`, `metadata_only`, `candidate`, `quarantined`, `rights_review_required`, `approved_for_specific_use`, and `rejected`. Never infer training permission from public availability, a dataset hub, a repository's code licence, or a model's licence. Rights for code, weights, media, metadata and benchmark annotations are separate.

## 6. Streaming, scale and compute discipline

Use streaming/indexed access for discovery and bounded experiments. Streaming reduces local storage requirements; it does not remove provider terms, network costs, compute limits, or the need to retain reproducible item/version manifests. Start with tiny permitted samples and loader tests. Do not attempt terabyte-scale downloads or launch paid compute without explicit approval and appropriate guardian involvement.

## 7. Current project truth

AURORA already has a growing text Knowledge Ocean, dataset/source registries, rights and quality gates, mixture planning, multimodal encoders and initial training infrastructure. Some modality and capability lanes remain planned or catalogue-only. The named datasets above are not all ingested or cleared. No corpus catalogue entry proves model capability, and no training run should begin until exact data, rights, compute, and evaluation preflight are approved.
