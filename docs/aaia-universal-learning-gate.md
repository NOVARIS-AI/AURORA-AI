# AAIA Universal Learning Gate

**Architecture rule:** no information, behaviour, software capability, tool trace, experiment outcome, or feedback is allowed to enter AURORA's durable learning systems without passing through the AURORA Adaptive Intelligence Algorithm (AAIA).

This applies to both sides of the hybrid programme:

- **Traditional model learning:** pretraining corpora, fine-tuning examples, preference/outcome examples, tool-use demonstrations and continual-learning candidates.
- **Software capability learning:** connectors, tools, browser/document workflows, code, procedures, agent traces, test results and software-generated knowledge candidates.

## The pipeline

`source → quarantine → provenance/hash → automated AAIA assessment → approved staging → controlled training or capability registry → independent evaluation → AAIA feedback`

The gate is a mandatory automated decision boundary, not a claim that an algorithm can independently prove truth, ownership, copyright permission or safety. No human review queue is required. Machine-checkable, source-specific evidence remains required.

## Required evidence

Every candidate has a stable ID, kind, source/version, SHA-256, provenance, permission basis, automated privacy scan, automated safety scan, automated quality assessment and an independent evaluation plan. Human approval is not a required field.

Software capabilities and tool traces additionally require an automated test-report hash and least-privilege/security review. Experiment results additionally require held-out evaluation and regression review.

Missing or failed evidence means **blocked pending automated evidence**. No silent skipping, automatic trust, or direct insertion.

## What approval means

AAIA approval means a candidate is eligible for a separate, controlled learning workflow. It does not automatically:
- add text to a training corpus;
- install or execute software;
- grant a tool new permissions;
- change neural-network weights;
- promote a checkpoint;
- establish that a claim is true or that a licence is legally sufficient.

Traditional model weights change only during an explicit training run. Software enters a versioned, tested capability registry only after its gate approval. Model training from software demonstrations or outcomes requires a separately curated, rights-cleared dataset and its own held-out evaluation.

## Current implementation

- `aurora/learning_gate.py` applies the common evidence policy to all six candidate kinds and verifies approvals against the exact training-file SHA-256.
- `scripts/train.py` and `scripts/finetune_chat.py` now require `--aaia-gate-report`; they refuse to train unless the report contains one approved `traditional_training_data` decision for the exact bytes being trained.
- `scripts/run_first_experiment.py --launch` also requires the AAIA report and passes it into the foundation trainer.
- `scripts/architecture_lab.py` requires the same exact-hash AAIA receipt for every architecture sweep training run.
- `aurora/software_registry.py` stages software capabilities and tool traces only after AAIA approves both artifact and test-report hashes; the report itself must be valid JSON with `passed: true` and zero failed tests.
- `aurora/knowledge_river.py` requires an exact-hash `knowledge_candidate` receipt for every selected source before processing it.
- A starter metadata template is available at `configs/aaia-learning-candidate.example.json`.
- `aurora/experiment_runner.py` runs only experiment IDs explicitly approved against the exact plan hash and only through trusted evaluator callbacks registered by project code. It never executes plan text as code and never authorises checkpoint promotion.
- Tests cover blocked evidence, software security checks, plan tampering, evaluator registration and execution budgets.

## Current limitations

This is an initial policy engine, not a complete autonomous learning platform. Foundation pretraining and supervised chat fine-tuning now enforce exact-hash AAIA receipts. Existing dataset registry/review checks remain in force as an additional layer. Any future connector, browser/document tool, or experience-capture runtime must use the same gate before it is deployed or its traces are retained as learning inputs. The registry is staging only; it is not a live connector execution framework.


## Autonomous operation and limitations

AAIA is designed to run without a human review workforce. It must record the rule, signals, source hashes, model/rule version and reasons behind each decision so classifications can be reproduced and corrected when the algorithm improves. Low-confidence and conflicting material remains in uncertain/disputed stores rather than being silently called true or false.

Automated privacy and safety checks are screening systems, not perfect detectors. Rights/permission evidence must be machine-readable and tied to the source/version; a public URL alone is not permission. A failed or unknown permission check blocks weight-training use but does not need to block permitted exposure and retrieval. This preserves broad knowledge exposure without allowing unknown-rights material into the training corpus.
