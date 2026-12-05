# AURORA Adaptive Intelligence Algorithm (AAIA) v1

## Goal

AAIA is a research coordinator that turns measured capability outcomes into learning-strategy proposals and controlled experiments. It is designed to support strategies not anticipated by the original developers: a model or researcher may submit a new strategy description, and the system can validate and record it without executing arbitrary generated code.

## Modules

- `aurora/capability_discovery.py`: groups evaluation outcomes and identifies observed weak areas using explicit failure-rate thresholds.
- `aurora/learning_strategy.py`: validates extensible strategy descriptions and selects only implemented strategies with measured results.
- `aurora/experiment_engine.py`: compares baseline and candidate aggregate metrics with sample-count and finite-value checks.
- `aurora/self_improvement.py`: creates deterministic, review-gated proposals. It cannot modify source code, policies, datasets or checkpoints.
- `aurora/adaptive_engine.py`: coordinates gap discovery and creates validation plans.
- `scripts/run_adaptive_review.py`: command-line entry point for evaluation JSON.

## Run it

Create a JSON file containing actual evaluation outcomes:

```json
[
  {"capability": "document_search", "success": true},
  {"capability": "document_search", "success": false},
  {"capability": "evidence_citation", "success": false}
]
```

Then run:

```bash
python scripts/run_adaptive_review.py \
  --evaluations data/capability-evaluations.json \
  --output experiments/adaptive-review.json \
  --minimum-observations 2 \
  --failure-threshold 0.5
```

The report identifies only gaps supported by the supplied observations and produces improvement hypotheses with validation plans. It does not prove why a capability failed.

## Open-ended strategy discovery

A strategy proposal is a structured description containing an ID, name, method, objective, assumptions and risks. The proposal may describe a method not built into AURORA. This makes the research process extensible without treating model-generated code as trusted.

To test a strategy, a developer must implement it behind a reviewed interface, add tests, run it in a bounded environment and record comparable results. The selector only considers strategies explicitly marked `implemented` and having a measured value for the requested metric. It never selects a proposal merely because its description sounds promising.

## Experimental discipline

For a meaningful comparison:
1. define the task and metric before running the experiment;
2. use the same held-out task set for baseline and candidate;
3. record sample counts, data versions, configuration and random seeds;
4. compare more than one metric where appropriate;
5. inspect failure cases, uncertainty and regressions;
6. repeat experiments when results may be noisy;
7. keep the baseline and reject regressions.

The v1 comparison function checks finite aggregate metrics and minimum sample counts. It does not calculate confidence intervals, control for task difficulty, execute experiments or promote checkpoints. Those are explicit future improvements.

## Self-improvement boundary

AAIA may propose changes to its own algorithms, but v1 does not autonomously rewrite or execute code. It cannot alter permission checks, safety rules, provenance requirements or checkpoint promotion gates. Any future automated code experimentation must use isolated branches/sandboxes, resource limits, test suites, security review and human-approved merge/promotion.

## Current implementation status

Implemented: the five Python research modules, a JSON CLI, and unit tests for proposal validation, gap discovery, metric comparison and review gates.

Not implemented: automatic experiment generation/execution, model-generated strategy discovery from live interaction, statistical confidence analysis, autonomous code modification, browser access, continual training or automatic checkpoint promotion.

This is a working first research prototype—not a self-improving general intelligence system.
