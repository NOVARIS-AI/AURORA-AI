# Controlled Adaptive Experiment Runner

The runner is the execution stage after AAIA has identified a capability gap, generated competing hypotheses and received explicit human approval.

## Approval manifest

The approval file must bind approval to the exact canonical JSON plan hash and list only the experiment IDs approved by the operator:

```json
{
  "human_approved": true,
  "plan_sha256": "<SHA-256 of the exact plan JSON object>",
  "approved_experiment_ids": ["<experiment-id>"]
}
```

The runner rejects changed plans, unknown IDs, missing adapters, duplicate IDs, malformed budgets, and runs that exceed the configured experiment or step limits.

## Trusted evaluator adapters

The runner accepts an in-process mapping from known strategy IDs to trusted evaluator callbacks. It does not import modules named by a plan, evaluate generated code, run shell commands, or treat model-generated instructions as executable. Each adapter receives the experiment ID, capability, arm, seed, sample minimum, step budget and strategy description. It must return measured aggregate metrics and the same `held_out_task_set_sha256` for both baseline and candidate; the runner rejects mismatched or missing task-set hashes.

The first integration is an API, not a ready-made production training adapter. A real adapter must bind to the actual AURORA model, dataset and evaluator, record hashes and resource usage, and prove that both arms used equivalent held-out tasks. Test fixtures are software tests only and must never be presented as model capability evidence.

## Outputs

The result contains both arms' metrics, a basic aggregate comparison, execution status, plan/approval hashes and an explicit prohibition on checkpoint promotion. AAIA must review uncertainty, error categories, regressions and independent validity before any subsequent decision.

The runner's execution flag means a registered evaluator callback actually ran. It does not mean the model improved, that weights were promoted, or that the resulting data is automatically approved for training.
