# AURORA hybrid training and autonomous learning architecture

## Status

**Research architecture / planned system.** This document defines how AURORA's existing model-training foundation should connect to a future software-enabled learning environment. It does not claim that internet acquisition, autonomous research, tool-use learning, continual learning, or automatic checkpoint promotion is implemented.

## Core principle

AURORA combines traditional neural-network training with software-enabled knowledge acquisition and experience-based learning.

- **Software supplies capabilities and a safe environment:** search, browsing, document parsing, data processing, structured storage, verification utilities, and task tools.
- **Algorithms define the learning process:** objectives, task protocols, permitted actions, feedback, data-quality checks, and evaluation.
- **The AURORA model learns behaviours and representations:** it is trained to select, sequence, and use available capabilities rather than relying only on hard-coded scripts.
- **The training system changes model weights:** only a documented training or fine-tuning run updates a model checkpoint. Tool access, retrieval, and stored knowledge do not by themselves change weights.

The goal is to avoid manually hard-coding every capability while retaining reliable software controls and measurable learning.

## The integrated learning lifecycle

### 1. Foundation pretraining

Train AURORA's own randomly initialised model on a permitted, documented corpus using the current autoregressive language-model objective. This establishes the baseline model and training/evaluation discipline.

Pretraining is not replaced by autonomous acquisition. It remains the foundation on which later learning stages build.

### 2. Software capability environment

Expose carefully scoped tools through typed interfaces. Initial capabilities may include read-only search, page retrieval, document parsing, text extraction, dataset inspection, structured knowledge storage, and deterministic validation utilities.

The environment should provide:
- tool descriptions and schemas;
- examples and demonstrations of correct tool use;
- explicit task objectives and permitted action boundaries;
- observable inputs, outputs, errors, and provenance;
- feedback signals that distinguish success, failure, uncertainty, and partial completion.

The model should learn how and when to use tools from instruction, demonstrations, practice, and feedback. Merely exposing a tool does not establish that the model can use it reliably.

### 3. Hybrid discovery and research

Use a hybrid objective-selection policy:
- the system can identify candidate knowledge gaps from evaluation results and the knowledge store;
- a human can also specify a research goal or subject;
- the research planner converts an approved goal into bounded questions and acquisition tasks.

Internet acquisition is broad in subject coverage, but not unrestricted in source access or data use. Respect access controls, robots and site terms where applicable, privacy, copyright, dataset licences, and rate limits. Do not collect credentials, private records, or restricted material.

### 4. Raw knowledge intake — the Knowledge Ocean

Preserve acquired source material as an evidence-bearing raw record before attempting to make it a trusted conclusion.

Each record should retain, where available:
- source URL or stable identifier;
- publisher/author and publication or update date;
- retrieval timestamp;
- content hash and document identity;
- acquisition method and applicable usage/permission metadata;
- extracted text location or segment references;
- processing version and any transformation history.

Raw intake is not endorsement. Unverified, contradictory, outdated, and low-confidence information remains labelled as such. Store only material that may lawfully and safely be retained; where retention or training rights are unclear, keep only permitted metadata or discard the content.

### 5. Knowledge River — processing and verification

Transform raw records through distinct, auditable stages:

1. **Normalise:** parse formats, identify language, segment documents, and remove technical noise without losing source references.
2. **Deduplicate:** identify exact and near-duplicate records and preserve links to original sources.
3. **Group:** cluster by subject, entities, concepts, time period, and relationships.
4. **Extract claims:** separate individual claims from commentary, opinion, examples, and instructions.
5. **Trace evidence:** link each claim to the exact supporting passages and source records.
6. **Compare:** find agreement, contradiction, missing context, and changes over time.
7. **Assess:** estimate source quality, independence, recency, and evidential support.
8. **Label uncertainty:** classify claims as supported, disputed, unverified, refuted, outdated, or unknown, with reasons and review dates.
9. **Update carefully:** preserve historical conclusions and revise current status when new evidence warrants it.

Do not use a simple majority vote among websites as truth. Multiple pages may copy one source. Verification should consider source independence, primary evidence, expertise, methodology, dates, and the type of claim. Confidence labels are evidence assessments, not guarantees.

### 6. Knowledge Reservoir — external knowledge

Store organised knowledge separately from model weights. The reservoir should support retrieval, provenance tracing, version history, contradiction handling, and expiry/re-review policies.

This allows the integrated system to use newly acquired information without waiting for a model training run. It also makes it possible to inspect and correct knowledge records without retraining the model.

### 7. Learning-data construction

Create candidate learning examples from approved material, with task-specific formats:

- permitted raw text for continued pretraining;
- instruction/response examples for supervised fine-tuning;
- question-answer and explanation examples grounded in cited evidence;
- tool-use demonstrations containing action, observation, outcome, and provenance;
- comparison or uncertainty examples for evidence assessment;
- validated task traces, including carefully labelled failures and corrections.

Do not convert every scraped page into a target answer. Do not train the model to repeat a claim merely because it appeared frequently. Preserve uncertainty and source attribution where the task requires it.

Every dataset needs documented source, licence/permission basis, collection date, transformation steps, deduplication, quality checks, and train/validation/test split identities. Keep evaluation sets independent from training and prompt-development data.

### 8. Training integration

The learning pipeline feeds the existing training system through explicit experiment types:

- **Foundation pretraining:** initial broad language learning.
- **Continued pretraining:** carefully curated additional permitted text, when justified by a measured gap.
- **Supervised fine-tuning:** high-quality demonstrations of desired responses and tool-use behaviour.
- **Preference or outcome-based optimisation:** only after reliable preference/outcome labels and a suitable, validated training method exist.
- **Continual-learning experiments:** controlled updates that test retention, transfer, and forgetting.

Each run creates a candidate checkpoint. It never silently overwrites the stable baseline.

### 9. Evaluation, promotion, and rollback

Compare every candidate with the previous approved checkpoint using:
- held-out language modelling metrics where applicable;
- task-specific research, extraction, verification, and tool-use benchmarks;
- factuality and evidence-attribution checks;
- tool reliability and permission-boundary tests;
- regression tests for previously learned capabilities;
- contamination, memorisation, and data leakage checks;
- compute, data volume, and training-time records.

Promote a candidate only when predeclared acceptance criteria are met. Preserve the previous checkpoint and experiment manifest for rollback. Automated evaluation may recommend promotion; consequential release decisions should follow a documented approval policy.

## What is fixed by software and what is learned by the model?

| Software/environment responsibility | Model-learning responsibility |
|---|---|
| Enforce access permissions and rate limits | Learn which permitted tool is useful for a task |
| Parse files and return structured observations | Interpret observations and decide what to inspect next |
| Preserve hashes, URLs, timestamps, and provenance | Learn to cite and reason from evidence |
| Run deterministic duplicate and schema checks | Learn to recognise semantic overlap and uncertainty |
| Enforce dataset rights gates and split boundaries | Learn from approved examples |
| Run benchmarks and record results | Improve task performance through training |

Do not ask a neural network to replace deterministic security, permission, provenance, or data-integrity controls. The model may assist with semantic judgements, but uncertain or high-impact decisions need explicit checks.

## Learning efficiency: how to test the hypothesis

The proposed system is a research hypothesis, not a proven shortcut to frontier intelligence. Compare it with a traditional-only baseline under controlled budgets.

For the same target tasks, record:
- training tokens and dataset size;
- compute time and hardware;
- number and quality of demonstrations;
- tool calls and retrieval costs;
- task success and factual accuracy;
- generalisation to unseen tasks;
- regressions and forgetting;
- human review effort.

Run ablations: model-only, model plus retrieval, model plus demonstrations, and the full hybrid pipeline. This reveals which component actually contributes improvement.

## Implementation order

1. Finish foundation readiness: end-to-end tiny training smoke test, checkpoint reload/evaluation, data-split integrity, reproducibility checks, and tokenizer research.
2. Specify the typed tool protocol and permission model.
3. Build a harmless read-only research prototype with provenance-preserving raw intake.
4. Build deterministic normalisation, hashing, deduplication, and structured storage.
5. Add claim extraction, evidence linking, contradiction handling, and uncertainty labels.
6. Build a reviewed dataset-construction pipeline.
7. Train and evaluate a first tool-use or evidence-grounded behaviour experiment.
8. Add controlled continued-pretraining and continual-learning experiments only when evaluation justifies them.
9. Automate bounded discovery and research cycles with monitoring, budgets, and approval gates.

## Non-goals and safeguards

- No unrestricted autonomous self-modification.
- No automatic training on everything found online.
- No treating model-generated text as verified evidence merely because the model produced it.
- No claim that tool access equals learned capability.
- No claim of continuous learning until checkpoint updates, retention, and evaluation are demonstrated.
- No promotion based only on training loss.
- No use of data without an adequate permission and provenance basis.

The intended result is one integrated research system: traditional training establishes the model; software provides capabilities and experience; algorithms organise learning; the model learns behaviours; and independent evaluation determines whether it genuinely improved.
