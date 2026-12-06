# AI-powered Knowledge Lobby

AURORA uses configured AI providers as investigative workers. Collected source text and extracted claims first enter a Knowledge Lobby; the AI review runner compares each claim against the supplied source material and routes the result into evidence-aware knowledge buckets.

## Provider configuration

The default provider is Groq, using its OpenAI-compatible chat-completions endpoint:

- `GROQ_API_KEY`: secret API key (set as a GitHub Actions secret or local environment variable)
- `GROQ_MODEL`: optional model ID; default `llama-3.3-70b-versatile`
- `GROQ_BASE_URL`: optional endpoint override; default `https://api.groq.com/openai/v1`

To configure multiple OpenAI-compatible providers, set `AURORA_REVIEW_PROVIDERS` to a JSON array. Each entry has `name`, `base_url`, `model`, and `api_key_env`. Store keys only in environment secrets; never commit keys to Git. Providers must use HTTPS.

Example configuration (no credentials included):

```json
[
  {"name":"groq","base_url":"https://api.groq.com/openai/v1","model":"llama-3.3-70b-versatile","api_key_env":"GROQ_API_KEY"},
  {"name":"provider_two","base_url":"https://provider.example/v1","model":"model-id","api_key_env":"PROVIDER_TWO_API_KEY"}
]
```

## Knowledge Lobby input

The lobby is a JSON object with `schema_version: 1`, `claims`, and `sources`. Claims have `claim_id` and `text`. Sources have `source_id`, `text`, and optionally `title`, `url`, `published_at`, `source_type`, and `content_sha256`. Source text should be bounded excerpts or document segments already acquired through the permitted Knowledge Ocean pipeline.

## Run

```bash
python scripts/run_ai_knowledge_review.py --lobby data/knowledge-lobby/lobby.json --output reports/knowledge-lobby-ai-review.json
```

## Routing

- Provider agreement on `supports`: `supported_information_candidate`
- Provider agreement on `refutes`: `bad_information_candidate`
- Disagreement or mixed assessments: `disputed_information`
- Insufficient or unavailable assessment: `unverified_information`

The first version requires at least two providers before a consensus bucket is assigned. If only one provider is configured or available, the claim stays unverified rather than treating a single model as an oracle.

## Anti-hallucination checks and limits

Every model citation must reference a source ID present in the lobby, and its quoted excerpt must occur exactly in that source's staged text. Fabricated source IDs and invented quotations are rejected. This checks citation grounding, not whether the interpretation is correct. Providers can share training data and blind spots; provider agreement is not proof. The system preserves provider rationales and disagreement for later re-investigation.

This version investigates claims supplied in the lobby. Claim extraction, automatic source discovery/fetching, publisher identity verification, source independence detection, and periodic re-review are separate upcoming components. No AI review result alone grants copyright permission, privacy clearance, or training eligibility. The training gate remains separate.
