# AURORA matched benchmarking and reference-component review

## Purpose
This milestone separates structural architecture inspection from measured task performance. The benchmark suite registry defines task-specific metrics for six initial S2 capability lanes. It does not claim those suites have been run.

## Evidence-first workflow
1. Select a suite and pin the exact model and dataset revisions.
2. Record the exact split, test count, hardware, software environment and run ID.
3. Record only metrics declared by that suite. Values must be finite numbers; missing metrics remain missing and are never filled with zero.
4. Complete a dataset contamination review. Results with unresolved contamination are retained as evidence but cannot be marked comparable.
5. Compare only records from the same suite, dataset revision, split and compatible hardware. Review each metric independently; no opaque composite score or cross-task leaderboard is produced.

The evaluator ingests an evidence JSON file; it does not download models, run inference, execute third-party code, or launch paid compute.

## Example input
Create `reports/benchmark-evidence-input.json`:
```json
{
  "results": [{
    "suite_id": "text_generation_core",
    "model_id": "org/model",
    "model_revision": "40-character immutable commit SHA",
    "dataset_id": "org/evaluation-set",
    "dataset_revision": "40-character immutable commit SHA",
    "dataset_split": "test",
    "hardware": "CPU/GPU model and memory",
    "software_environment": "OS, Python, framework and versions",
    "run_id": "unique reproducible run identifier",
    "test_count": 100,
    "contamination_review": "passed",
    "metrics": {
      "exact_match": 0.0,
      "token_f1": 0.0,
      "perplexity": 0.0,
      "tokens_per_second": 0.0,
      "time_to_first_token_ms": 0.0,
      "peak_memory_mb": 0.0
    }
  }]
}
```
Replace placeholders with actual measurements; zeroes above are schema examples, not performance claims.

Run:
```bash
python scripts/evaluate_benchmark_evidence.py
```

## Reference components
`configs/aurora-reference-components.json` records pinned upstream references and intended roles. A reference is not a fork, dependency, adopted component or permission to use model weights. Review source code license, checkpoint terms, dataset rights, security, dependencies and task-specific results independently. DreamerV3 is explicitly deferred to roadmap stage S6.

## Current execution boundary
No benchmark was executed by this milestone. No model weights were downloaded, no third-party model code was run, no remote or paid jobs were launched, no component was adopted, and no AURORA weights or training authorization changed.
