# Running the Knowledge Ocean AI investigation on GitHub

The manually triggered workflow `.github/workflows/knowledge-lobby-ai-review.yml` runs the bounded pipeline on GitHub-hosted CPU compute:

`Knowledge Ocean → Knowledge Exposure → Knowledge Lobby → Groq / configured AI providers → evidence-aware buckets`.

Before running, add `GROQ_API_KEY` as a repository Actions secret, or add `AURORA_REVIEW_PROVIDERS` as a secret containing the provider JSON configuration. The AURORA application Worker secrets are not automatically available to GitHub Actions; GitHub needs its own secret entry. Never paste API keys into workflow inputs, source files, commits, or chat logs. Check the provider account's age and usage terms and involve a parent/guardian where required.

Run it from GitHub: Actions → AURORA Knowledge Ocean AI Investigation → Run workflow. Supply permitted seed URLs and an explicit matching host allowlist. The crawler honours robots.txt, uses bounded page/depth limits and request delays, and fails closed when robots policy cannot be read. Do not enter private, login-only, paywalled or disallowed sources.

The workflow uploads only the AI review report and aggregate pipeline summary for seven days; raw crawl pages and the full lobby are not uploaded as artifacts. Provider output is provisional and does not update AURORA model weights. Training remains a separate rights/privacy/safety/evaluation-gated process.
