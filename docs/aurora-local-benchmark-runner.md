# AURORA local benchmark runner

This first executable runner evaluates only AURORA's native byte-level Transformer checkpoint. It does not dynamically import plugins or execute third-party model code.

## Run locally
Install the project's normal CPU dependencies, then provide:
- an existing AURORA checkpoint created by `scripts/train.py`;
- a separate held-out UTF-8 evaluation text file;
- a dataset identifier and a documented permission basis for evaluating on that file.

```bash
python scripts/run_local_benchmark.py \
  --checkpoint checkpoints/aurora-0.1.pt \
  --data path/to/held-out-evaluation.txt \
  --dataset-id local/approved-heldout-set \
  --evaluation-permission "Evaluation permitted under the source terms" \
  --device cpu
```

The runner hashes the checkpoint and evaluation file, records environment/hardware metadata, computes next-token perplexity and throughput, and emits a record compatible with the benchmark evidence validator. It rejects an evaluation file whose exact hash matches the checkpoint's recorded training-data hash. Keep the default contamination status `not_reviewed` until a real review has been completed; such a record is retained but cannot be marked comparable.

The benchmark measures the current small AURORA byte-level prototype only. It is not a benchmark of Qwen3-Omni, V-JEPA 2 or DreamerV3. Those references remain unexecuted and require separate vetted adapters, checkpoint terms review and task-specific evaluation datasets.

No training is performed, no model weights are changed, no network calls are made and no remote compute is launched.
