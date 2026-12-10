# Practical Track smoke-test data

## Intended model objective

The Practical Track is a separate, text-first adaptation route for AURORA's broad general-purpose assistant direction. It is **not** a standalone education chatbot and this smoke test must not narrow AURORA's overall capability roadmap.

For this first text-only phase, the small instruction set exercises ten cross-cutting behaviours:

1. instruction following and constrained output;
2. quantitative reasoning;
3. logical sequencing and multi-step reasoning;
4. programming fundamentals;
5. data transformation and structured output;
6. clear explanations;
7. summarisation;
8. planning;
9. language awareness;
10. uncertainty and non-fabrication.

These are pipeline coverage areas, not a claim that the model already supports every subject, trade, language, modality or tool. The broader AURORA roadmap remains open-ended and global. Multimodal training remains paused under the current text-first plan; this fixture uses text examples only.

## Generate the smoke-test package

Run:

```bash
python scripts/prepare_practical_smoke_data.py --output-dir ./aurora-practical-smoke-data
```

The deterministic generator writes:

- `train.jsonl`: 160 original synthetic instruction examples;
- `validation.jsonl`: 20 examples;
- `test.jsonl`: 20 examples;
- `eval_tasks.jsonl`: 60 separate tasks, 30 `targeted` and 30 `general`;
- `dataset_manifest.json`: counts, seed, SHA-256 hashes and rights-state metadata.

The JSONL conversation rows use the `messages` array expected by `notebooks/aurora-practical-lora-kaggle.ipynb`. Evaluation tasks use the schema in [dual-track evaluation](dual-track-evaluation.md); their optional `skill` field preserves finer-grained reporting labels while the existing comparator retains its `targeted` / `general` categories.

## Safety and interpretation

All examples are original, project-authored synthetic material. No Hugging Face corpus records or third-party model outputs are copied into this fixture. The manifest deliberately sets `training_authorized: false`: inspect the files and approve the package before uploading it to the private `AuroraFoundation/aurora-practical-data` repository or starting a Kaggle run.

This is a small pipeline smoke fixture, not a representative high-quality instruction corpus. Its deterministic short-answer evaluation is suitable for checking data loading, prediction export and paired comparison mechanics. It is not sufficient to establish broad reasoning, factuality, coding competence or general intelligence. The practical model must be compared with its own untouched base on exactly the same held-out tasks, and no capability claim should be made from this small test alone.

The smoke fixture does not alter model weights, approve any Foundation corpus source, authorize training automatically, or merge Practical Track pretrained weights into the independently initialized Foundation Track.


## Notebook authorization gate

The Kaggle notebook now fails closed unless the private dataset repository contains `dataset_manifest.json` and its `training_authorized` field is explicitly `true`. The generated smoke fixture intentionally sets it to `false`, so uploading it as-is cannot start training. Only change that field after reviewing the complete package and explicitly approving its use; the notebook prints a warning that this smoke fixture is not capability evidence.
