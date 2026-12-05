# AURORA software capability training track

## Purpose

AURORA has two distinct but connected development tracks:

- **Model learning:** gradient-based training changes AURORA's neural-network weights.
- **Software capability engineering:** code, connectors, policies, sandboxes, evaluators and task environments are implemented and tested as software. This track is not neural-network training.

The software track makes capabilities available and creates safe, repeatable experiences through which the model can learn to use them. Merely installing a connector or writing an algorithm does not teach the model.

## Architecture

```text
Task goal
  -> planner / model proposes an action
  -> policy gate checks permissions and scope
  -> tool adapter executes a bounded operation
  -> result validator checks schema and execution status
  -> provenance layer records source, time and hashes
  -> Knowledge River organises material and links claims to evidence
  -> evaluator compares the outcome with task criteria
  -> approved demonstration may enter a reviewed training dataset
  -> AURORA fine-tunes a candidate checkpoint
  -> held-out evaluation decides whether to keep or reject it
```

The model proposes; deterministic software enforces permissions, validates schemas and records what actually happened. Tool output is data, never executable instruction. Retrieved text and tool responses must be treated as untrusted input.

## Software track milestones

### S0 — Interfaces and contracts

Define typed tool request/response schemas, stable tool IDs, versioning, timeouts, error categories and provenance fields. Start with mock tools and local fixtures. No internet access is required.

Exit checks: valid and invalid schemas are tested; malformed results fail closed; timeouts and unavailable tools are represented honestly.

### S1 — Read-only research tools

Implement narrowly scoped tools for local document search, permitted web retrieval, document parsing and source metadata. Read-only is the default. Do not add arbitrary shell, unrestricted filesystem access or automatic website crawling.

Exit checks: every result has a source identifier and retrieval metadata; unsupported claims remain unverified; permission-denied tests pass.

### S2 — Knowledge Ocean → Knowledge River

Pass permitted raw material through normalisation, segmentation, deduplication, grouping, claim extraction and evidence linking. Preserve original source IDs and passage locations. Contradictions and uncertainty must remain visible; repeated copies are not independent evidence.

Exit checks: deterministic fixtures produce reproducible output; every extracted claim links to its source passage; no stage silently marks content true or training-approved.

### S3 — Model-in-the-loop practice

Expose only the tools needed for a small task set. Collect model proposals, tool calls, observations and evaluator feedback in a trace format. Begin with harmless tasks such as locating a paragraph in a supplied document, extracting a date with a citation, or grouping passages by an explicit topic.

Exit checks: evaluate on unseen task instances; count task success, unsupported claims, invalid calls, permission violations and unnecessary tool calls. Compare model-only with model-plus-tools.

### S4 — Reviewed experience-to-training

A successful tool trace is only a candidate demonstration. Before training, require source rights, privacy review, redaction, deterministic outcome verification, human approval, deduplication and train/validation/test separation. Keep failed traces for debugging, not as successful demonstrations.

Approved examples may be converted to supervised tool-use conversations. Train a separate candidate checkpoint and compare it with the baseline on held-out tool tasks and general regression tests. Never update the production checkpoint automatically.

### S5 — Broader integrations

Add browser workflows, file operations, scheduling, messaging or other connectors one at a time. Each integration needs least-privilege scopes, explicit approval for consequential writes, audit logs, rate limits, failure handling and security tests.

## What "training the software" means

We do not train Python scripts like a neural network. We:
1. implement the software components;
2. test them against fixtures, edge cases and failure conditions;
3. measure reliability and security;
4. improve the algorithms and interfaces from test results;
5. create practice environments and feedback for the model;
6. curate approved traces into datasets that can change the model's weights.

External AI providers may help draft or critique examples, but their output is not ground truth. Verify objective outcomes with deterministic checks where possible and trusted evidence where necessary.

## Separate scorecards

| Scorecard | What it measures |
|---|---|
| Software-only | schema correctness, tool reliability, provenance completeness, permission enforcement, reproducibility |
| Model-only | task performance with tools disabled |
| Model + tools | end-to-end task success, evidence quality, tool selection, call efficiency and safe behaviour |
| Learning effect | improvement after training on approved traces, measured on unseen tasks |
| Regression | whether new training harms earlier capabilities or safety |

A tool-enabled answer must identify when facts came from retrieval or an external tool. Do not attribute retrieved knowledge to the model's weights.

## Current implementation status

This document and the example curriculum are specifications, not proof that the complete tool environment exists. The repository currently contains early Knowledge River and evidence-review primitives, dataset governance, model pretraining and conversation fine-tuning infrastructure. A general browser agent, model-driven tool orchestration, trace capture and tool-use fine-tuning dataset are not yet implemented.

## Immediate next build

Implement a provider-independent, read-only tool protocol with mock adapters and deterministic tests. Then connect one local document-search task to the existing Knowledge River. Do not begin unrestricted internet or computer control before the permission and evaluation gates exist.
