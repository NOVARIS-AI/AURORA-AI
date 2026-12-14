# Practical Track Benchmark Runner

The runner connects an explicitly selected, already-available causal language model to the fixed Practical evaluation tasks. It performs inference only, writes predictions, and invokes the deterministic evaluator.

## Install

    pip install -e '.[practical-benchmark]'

For gated Hugging Face repositories, set HF_TOKEN in the environment. Never put tokens in command arguments, source files, notebooks, or reports.

## Run a base model

    python scripts/run_practical_benchmark.py --tasks ./practical-data/eval_tasks.jsonl --model Qwen/Qwen3-0.6B --revision IMMUTABLE_COMMIT --predictions ./reports/base-predictions.jsonl --report ./reports/base-benchmark.json

## Run a saved PEFT adapter

    python scripts/run_practical_benchmark.py --tasks ./practical-data/eval_tasks.jsonl --model EXACT_BASE_MODEL_ID --revision IMMUTABLE_COMMIT --adapter ADAPTER_ID_OR_LOCAL_DIRECTORY --predictions ./reports/adapter-predictions.jsonl --report ./reports/adapter-benchmark.json

Choose a model/revision/adapter that exists and that the operator may access. The model must fit available memory. CPU execution is supported but can be slow; use a small model for a smoke run. The runner does not auto-select or silently substitute a model. Remote custom code is disabled.

## Outputs and limits

- Predictions JSONL contains task_id and generated output.
- The JSON report records model/adapter identity, runtime versions, generation settings, task/prediction fingerprints, and exact-match results.
- Open-ended answers need separate human rubric review; no ratings are fabricated.
- Pin revision to an immutable commit for comparisons. Greedy decoding is used.
- This runner never trains, changes weights, uploads files, grants training authorization, or claims general capability. Synthetic smoke-task scores are pipeline checks only.