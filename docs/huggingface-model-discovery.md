# Read-only Hugging Face model discovery

AURORA can discover public Hugging Face model repositories as research candidates without downloading checkpoint files or running inference.

Run:

\`\`\`bash
python scripts/discover_huggingface_models.py
\`\`\`

The bounded query set covers the initial S2 anchor lanes: text, code, image-language, speech recognition, mathematics and structured data. Each search is capped at 12 results, paced at no more than 10 requests/minute, and records the immutable repository commit SHA returned by the Hub. The report is written to \`reports/huggingface-model-discovery.json\`.

Every result remains \`research_candidate_pending_review\`. A displayed license is an unverified repository claim, not proof of checkpoint rights or permission to use it. Before any implementation or checkpoint loading, review the exact model card, license and additional terms, source provenance, security status, dependencies, architecture compatibility and evaluation plan. Gated/private repositories are not accessed.

This is metadata discovery only: no model files are downloaded, no inference is executed, no remote jobs are launched, no training is authorized and no AURORA weights are changed. Network access occurs only when the operator explicitly runs the CLI; CI tests use mocked responses.
