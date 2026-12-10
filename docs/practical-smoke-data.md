# Practical Track smoke-test data

## Purpose and model scope

The Practical Track is a separate, text-first adaptation route for AURORA's broad general-purpose assistant direction. It is not a standalone education chatbot and this fixture must not narrow AURORA's global, open-ended capability roadmap.

This package now contains **1,200 synthetic instruction records** and **200 separate evaluation tasks**. It covers ten cross-cutting text behaviours: quantitative reasoning, instruction following, data transformation, coding, logical reasoning, explanation, summarisation, uncertainty, planning, and language awareness.

## Generate the package

\`\`\`bash
python scripts/prepare_practical_smoke_data.py --output-dir ./aurora-practical-smoke-data
\`\`\`

The deterministic generator writes:

| File | Records | Purpose |
|---|---:|---|
| \`train.jsonl\` | 1,000 | Training-loader and batching pipeline test only |
| \`validation.jsonl\` | 100 | Validation split plumbing |
| \`test.jsonl\` | 100 | Held-out split plumbing |
| \`eval_tasks.jsonl\` | 200 | Separate paired-evaluation pipeline checks |
| \`dataset_manifest.json\` | 1 | Counts, per-split skill distribution, seed, SHA-256 and rights metadata |

The instruction records use the \`messages\` schema expected by \`notebooks/aurora-practical-lora-kaggle.ipynb\`. Evaluation tasks preserve the existing \`targeted\` and \`general\` categories and include a skill label for reporting.

## Important quality and authorization boundary

These are original, project-authored synthetic examples generated from parameterized scenario families. They are useful for checking ingestion, split integrity, serialization, evaluation export, deterministic builds, and notebook safeguards. They are **not** a representative or quality-controlled general-purpose training corpus. Increasing the count does not make synthetic examples equivalent to diverse, natural, rights-cleared data. The examples may still contain template regularities and should not be used to claim model capability.

The manifest deliberately sets \`training_authorized: false\`. The notebook fails closed unless a reviewed dataset manifest explicitly sets that value to \`true\`. Do not flip this flag merely to make the smoke package train. Before real Practical Track training, build and review a substantially more diverse corpus from sources whose licenses and training permissions have been checked, deduplicate it, audit quality and contamination, and create fixed held-out evaluations.

The package does not upload itself to Hugging Face, launch Kaggle training, alter model weights, approve third-party source rights, or merge Practical Track weights into the independently initialized Foundation Track.
