# AURORA hybrid learning and software-integration roadmap

## Product direction

AURORA is an independent model research project with a hybrid capability strategy:

1. **Train the model itself.** AURORA owns its tokenizer, architecture, initial weights, pretraining, instruction tuning, inference and model-level evaluations.
2. **Integrate with software.** AURORA will eventually connect to selected software and task environments through explicit, testable tool interfaces. These integrations provide capabilities that model weights alone do not provide.
3. **Learn from verified experience.** With appropriate permission, task traces, demonstrations, outcomes and corrections may be curated into candidate training examples. They must pass privacy, rights, quality and safety checks before entering a dataset or training run.
4. **Measure both paths separately.** Evaluate the raw model without tools, then evaluate the integrated system with tools. Report which capabilities come from model weights, retrieval, memory or external software.

Software access does **not** automatically update model weights. Experience becomes learning only after a controlled data-curation, review, training and regression-evaluation process.

## Planned capability layers

### A. Software integration layer

- A provider-independent tool protocol with typed input/output schemas.
- Connectors for selected local and cloud software, added incrementally.
- Read-only access by default; explicit approval for writes, sends, purchases, publishing, deletion or other consequential actions.
- Sandboxed execution for code and file operations, with scoped permissions and resource limits.
- Tool-result validation, timeouts, retries, provenance and audit records.
- Clear reporting when a tool is unavailable or an action was not completed.

### B. Agent and automation layer — planning reference: OpenClaw-inspired abilities

This is a **future planning reference**, not an implementation or a claim that AURORA currently has these abilities. The aim is to study the useful capability categories associated with personal agent systems and design AURORA's own safe, modular implementation.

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

### C. Experience-to-training pipeline

1. Capture only an explicitly permitted task trace or demonstration.
2. Remove secrets and unnecessary personal information; preserve provenance and permission metadata.
3. Validate the tool outcome and label success, failure, uncertainty and human correction.
4. Review examples for quality, duplication, contamination and policy compliance.
5. Store approved examples in a versioned dataset with documented licence/permission.
6. Train a candidate checkpoint separately from the stable baseline.
7. Evaluate on held-out tasks and regression suites before considering promotion.

Tool logs are not automatically training data. Failed or unverified actions must not be presented as successful demonstrations.

## Research and release gates

A capability is not considered implemented merely because it appears in a plan or interface. Each stage needs:
- a documented interface and permission model;
- unit and integration tests, including denial and failure cases;
- reproducible evaluation tasks;
- provenance and privacy review;
- a clear statement of whether the result came from model weights, memory/retrieval or a tool;
- measured reliability before broader access.

## Staged order

1. Stabilise the current model, training, evaluation and local chat foundations.
2. Complete the architecture-lab and CI audit; repair failures based on actual logs.
3. Define the tool protocol and a harmless, read-only local integration prototype.
4. Add the agent orchestration and approval model.
5. Add selected OpenClaw-inspired capability categories one by one, after security and reliability tests.
6. Build the verified experience-to-training pipeline.
7. Evaluate model-only and tool-augmented performance independently.
