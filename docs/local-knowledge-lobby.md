# Local AI Knowledge Lobby review

AURORA's Knowledge Lobby can be assessed by a model that the user has already
installed and is running on their own device. This path is intentionally
loopback-only: the review client accepts `localhost`, `127.0.0.1`, or
`::1`, and refuses hosted endpoints. It needs no provider API key and makes
no outbound AI-provider request.

## Responsibilities

1. The Knowledge Ocean stages source text with URL, timestamp, content hash,
   and source metadata.
2. The Lobby preserves claims, origin-source links, and untrusted source text.
3. The local model produces a provisional evidence assessment.
4. AURORA validates every cited source ID and requires each quote to occur
   exactly in the staged source text.
5. AAIA and the separate rights, privacy, safety, quality, and evaluation
   controls determine whether a dataset can enter a training run.

A local model can hallucinate, misunderstand context, or repeat errors in its
training data. A valid quotation proves only that the quotation occurs in the
staged text; it does not prove that the source is accurate or independent.
One model's assessment is never treated as consensus or ground truth.

## Run it

Install and start a local model server yourself. For example, an already
installed Ollama server commonly exposes an OpenAI-compatible endpoint at
`http://127.0.0.1:11434/v1`. Choose a model that is compatible with your
device and whose licence permits your intended use. AURORA does not download
models automatically and does not require a cloud account.

Then run:

```bash
python scripts/review_lobby_local.py \
  --lobby data/knowledge-ocean/knowledge-lobby.json \
  --output data/knowledge-ocean/local-review.json \
  --model YOUR_INSTALLED_LOCAL_MODEL
```

The default endpoint is `http://127.0.0.1:11434`. To use another local
server, pass `--endpoint http://127.0.0.1:PORT`. Remote hostnames and IP
addresses are rejected. The server must expose the OpenAI-compatible
`/v1/chat/completions` route.

## Training boundary

Review output is not a training dataset. This reviewer always records
`training_eligibility: not_granted` and `weight_update_allowed: false`.
A separate dataset must have documented source, version, rights/permission
basis, privacy and safety checks, quality checks, exact hashes, and a
held-out evaluation plan. An AAIA receipt must approve the exact training
file hash before the training command can use it.

AURORA's existing tiny bootstrap experiment uses original project-authored
instructional text and trains from random initialisation. It is a pipeline
smoke experiment, not broad-knowledge pretraining. Do not add ChatGPT outputs
or assessments as AURORA training examples.
