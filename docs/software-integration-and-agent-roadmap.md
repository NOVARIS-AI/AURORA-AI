# AURORA hybrid learning and software-integration roadmap

## Product direction

AURORA is an independent model research project with a hybrid capability strategy:

1. **Train the model itself.** AURORA owns its tokenizer, architecture, initial weights, pretraining, instruction tuning, inference and model-level evaluations.
2. **Provide a software capability environment.** Integrate selected software and task environments through explicit, testable tool interfaces. These provide capabilities that model weights alone do not provide.
3. **Teach the model to use capabilities.** Tool descriptions, task objectives, demonstrations, practice, observations and feedback form learning experiences. The goal is for AURORA's own model to learn when and how to use available tools, rather than hard-coding every behaviour into scripts.
4. **Acquire and process knowledge.** A hybrid discovery process can identify knowledge gaps or accept human-set research goals. Permitted raw information enters a provenance-preserving Knowledge Ocean, then passes through Knowledge River processing: normalisation, grouping, deduplication, claim extraction, evidence comparison, verification and uncertainty labelling.
5. **Learn from verified experience.** With appropriate permission, validated task traces, demonstrations, outcomes and corrections may be curated into candidate training examples. They must pass privacy, rights, quality and safety checks before entering a dataset or training run.
6. **Measure both paths separately.** Evaluate the raw model without tools, then evaluate the integrated system with tools. Report which capabilities come from model weights, retrieval, memory or external software.

Software access does **not** automatically update model weights. The software environment supplies capabilities; algorithms define tasks, feedback and quality gates; the model develops behaviours through training. Experience becomes model learning only after controlled data curation, training and regression evaluation.

The complete integrated lifecycle is specified in [the hybrid training and autonomous learning architecture](hybrid-training-and-autonomous-learning.md).

## Planned capability layers

### A. Software integration layer

- A provider-independent tool protocol with typed input/output schemas.
- Connectors for selected local and cloud software, added incrementally.
- Read-only access by default; explicit approval for writes, sends, purchases, publishing, deletion or other consequential actions.
- Sandboxed execution for code and file operations, with scoped permissions and resource limits.
- Tool-result validation, timeouts, retries, provenance and audit records.
- Clear reporting when a tool is unavailable or an action was not completed.

### B. Agent and automation layer — planning reference: OpenClaw-inspired abilities

This is a **future planning reference**, not an implementation or a claim that AURORA currently has these abilities. The aim is to study useful capability categories associated with personal agent systems and design AURORA's own safe, modular implementation.

Planned categories to evaluate:
- **Messaging and channel adapters:** connect approved communication channels; distinguish drafting from actually sending.
- **Browser and web tasks:** navigate permitted sites, gather information and complete bounded workflows.
- **Computer and device actions:** interact with explicitly authorised environments through narrow, observable interfaces.
- **Skills and tool extensions:** discover, install, version and validate modular capabilities with permission boundaries.
- **Scheduled and event-driven tasks:** run user-approved recurring jobs and respond to configured triggers.
- **Persistent task context:** maintain scoped task state and user-approved preferences, with inspection and deletion controls.
- **Multi-step agent orchestration:** plan, call tools, inspect results, recover from errors and ask for approval at consequential boundaries.
- **Observability:** show plans, tool calls, outcomes, failures, permissions and execution history.

No unrestricted shell, filesystem, browser, messaging or device access is assumed. Each connector must have a threat model, least-privilege permissions, sandboxing where applicable, explicit consent, and tests for both allowed and denied actions.

### C. Knowledge Ocean and Knowledge River

1. Acquire only material that may lawfully and safely be accessed and retained.
2. Preserve source identity, URL, dates, hashes, retrieval time and permission/provenance metadata.
3. Normalise, segment and deduplicate material while retaining links to original sources.
4. Group documents and concepts by subject, entities and relationships.
5. Extract individual claims and link each to supporting passages.
6. Compare evidence, source independence, dates, contradictions and missing context.
7. Label knowledge as supported, disputed, unverified, refuted, outdated or unknown, with reasons and review dates.
8. Store organised knowledge separately from model weights so new information can be retrieved without waiting for retraining.

Raw intake is not truth, and broad acquisition does not mean unrestricted collection. Do not treat repeated copies of one claim as independent confirmation. Do not automatically train on collected pages.

### D. Experience-to-training pipeline

1. Capture only an explicitly permitted task trace or demonstration.
2. Remove secrets and unnecessary personal information; preserve provenance and permission metadata.
3. Validate the tool outcome and label success, failure, uncertainty and human correction.
4. Review examples for quality, duplication, contamination and policy compliance.
5. Store approved examples in a versioned dataset with documented licence/permission and clean data splits.
6. Train a candidate checkpoint separately from the stable baseline using the appropriate method: continued pretraining, supervised fine-tuning, or a later validated outcome-based method.
7. Evaluate on held-out tasks and regression suites before considering promotion; preserve rollback to the previous checkpoint.

Tool logs are not automatically training data. Failed or unverified actions must not be presented as successful demonstrations. Model-generated claims are not verified evidence merely because the model generated them.

## What remains deterministic software

Security permissions, access boundaries, rate limits, source hashes, provenance records, schema checks, dataset split integrity and checkpoint promotion gates must be enforced by software. The model can help with semantic classification and evidence assessment, but it must not be trusted to override these controls.

## Research and release gates

A capability is not considered implemented merely because it appears in a plan or interface. Each stage needs:
- a documented interface and permission model;
- unit and integration tests, including denial and failure cases;
- reproducible evaluation tasks;
- provenance, privacy and data-rights review;
- a clear statement of whether the result came from model weights, memory/retrieval or a tool;
- measured reliability before broader access.

Compare the hybrid method against traditional-only baselines using declared data, compute and time budgets. Run ablations to identify whether improvements come from model training, retrieval, demonstrations or tools.

## Staged order

1. Stabilise the current model, training, evaluation and local chat foundations.
2. Complete end-to-end smoke tests, data-split integrity, checkpoint validation, tokenizer research and CI audit.
3. Define the tool protocol and a harmless, read-only local integration prototype.
4. Build provenance-preserving raw intake and deterministic Knowledge River processing.
5. Add evidence-linked claim assessment, contradiction handling and uncertainty labels.
6. Add the agent orchestration and approval model.
7. Build the reviewed experience-to-training pipeline and teach a narrow tool-use behaviour.
8. Add selected OpenClaw-inspired capability categories one by one, after security and reliability tests.
9. Evaluate model-only and tool-augmented performance independently; introduce controlled continual-learning experiments only when justified by results.
