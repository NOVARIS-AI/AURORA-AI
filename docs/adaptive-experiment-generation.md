# Adaptive Experiment Generation v1

AAIA can now turn measured capability gaps into multiple competing experiment proposals. The planner creates controlled A/B designs, explicit metrics, sample requirements, resource budgets, seeds, risks and required provenance checks.

## Workflow

First create an evaluation review:

```bash
python scripts/run_adaptive_review.py \
  --evaluations data/capability-evaluations.json \
  --output experiments/adaptive-review.json
```

Then generate a bounded plan:

```bash
python scripts/plan_adaptive_experiments.py \
  --review-report experiments/adaptive-review.json \
  --output experiments/adaptive-plan.json \
  --max-experiments 6 \
  --max-steps-per-experiment 100 \
  --minimum-samples 20
```

## What it does

For each observed gap, v1 proposes up to three alternative research directions: retrieval practice, scaffolded practice and contrastive examples. These are hypotheses, not guaranteed improvements. The plan fixes a primary metric, requires the same held-out tasks for baseline and candidate, sets a minimum sample count, records a deterministic seed, and caps the number of experiments and training steps.

The planner does not decide that a strategy is scientifically correct. It does not generate or execute Python code, launch training, access the internet, alter model weights, or promote a checkpoint. An operator must review each proposal, implement an approved strategy in tested code, and run it in a bounded environment.

## Next research milestone

A future experiment runner can consume approved plans through a narrow strategy interface, record exact code/data/checkpoint hashes and results, and call the existing comparison engine. Before it can run training, it needs explicit resource limits, cancellation, isolation, held-out evaluation and operator approval. Results should feed back into capability evaluation—not directly rewrite the model or its safety controls.
