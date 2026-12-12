# Kaggle Practical Track benchmark notebook

Notebook: `notebooks/aurora-practical-benchmark-kaggle.ipynb`.

This separate inference-only notebook downloads fixed evaluation tasks and a
previously saved adapter from private Hugging Face repositories. It runs the
same base model with the adapter disabled and enabled, then produces a paired
comparison. It does not train, resume training, upload outputs, or modify
weights.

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
meaningful comparisons. Outputs remain in Kaggle; no upload is performed.
