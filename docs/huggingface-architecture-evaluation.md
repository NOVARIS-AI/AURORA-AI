# Hugging Face architecture evaluation

This stage compares public model-repository metadata with AURORA's experimental modern 70M research target.

Run model discovery first:

\`\`\`bash
python scripts/discover_huggingface_models.py
\`\`\`

Then evaluate pinned candidates:

\`\`\`bash
python scripts/evaluate_huggingface_architectures.py
\`\`\`

The report is written to \`reports/huggingface-architecture-evaluation.json\`. It compares only structural fields returned in the Hub model config: hidden width, layer count, attention heads, KV heads, vocabulary size and maximum position length. Missing values remain unknown. The evaluator does not invent architecture details from model names or tags.

A structural match is not evidence of model quality, functional compatibility, rights clearance or suitability for AURORA. Candidates remain pending review. The next gate is inspection of the exact pinned implementation/config, independent checkpoint-rights review, dependency/security review, and matched task-specific benchmarks.

No checkpoint files are downloaded, no inference or benchmarks are executed, no model is adopted, no AURORA weights are changed and no training is authorized.
