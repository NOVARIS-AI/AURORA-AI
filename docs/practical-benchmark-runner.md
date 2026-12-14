# Kaggle Practical Track benchmark notebook

Notebook: `notebooks/aurora-practical-benchmark-kaggle.ipynb`.

This separate inference-only notebook downloads fixed evaluation tasks and a
previously saved adapter from private Hugging Face repositories. It runs the
same base model with the adapter disabled and enabled, then produces a paired
comparison. The runner uses Accelerate's automatic device placement so CUDA
is used when available (the Kaggle notebook separately requires a GPU), and
records the CUDA device, input-embedding device, and model device map in each
report. Inputs are placed on the input-embedding device, which also supports
models split across devices. It does not train, resume training, upload
outputs, or modify weights.

## Kaggle setup

Enable Internet and GPU. Add Kaggle Secrets:
- `HF_TOKEN`
- `HF_PRACTICAL_DATASET_REPO` (dataset repo ID)
- `HF_PRACTICAL_MODEL_REPO` (private model repo ID)

The dataset repo must contain `eval_tasks.jsonl`. The model repo must contain
the selected adapter under `adapters/<base_id>/`, including
`adapter_config.json` and adapter weights. The adapter must match the exact
base model selected in the notebook.

The notebook defaults to `qwen3-0.6b` as a low-resource pipeline smoke test.
Larger candidates need more GPU memory. Pin an immutable model revision for
meaningful comparisons. Set `MODEL_REVISION`, `DATASET_REVISION`, and
`ADAPTER_REVISION` in the first code cell to immutable 40-character Hugging
Face commit SHAs. The notebook passes these revisions to model loading and
both repository downloads, then records them in the paired comparison report.
If any are unset, it prints a reproducibility warning and marks the comparison
as not fully revision-pinned. Outputs remain in Kaggle; no upload is performed.
