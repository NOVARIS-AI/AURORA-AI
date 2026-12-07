# Hugging Face in AURORA: beyond corpus collection

Hugging Face is treated as a research and engineering ecosystem, not only a
dataset source. AURORA's integration map covers eight non-corpus roles:

1. **Model and architecture research** — inspect model cards, configurations,
   processors, tokenizer designs and task coverage; benchmark reference
   checkpoints without conflating them with AURORA weights.
2. **Reusable libraries and components** — evaluate Transformers, Diffusers,
   Tokenizers, Accelerate, PEFT, TRL, Sentence Transformers, timm, Safetensors
   and LeRobot as optional components. Each dependency needs license,
   security, version and compatibility review.
3. **Spaces and prototypes** — inspect research demos and prototype evaluation
   interfaces. Spaces are untrusted external applications, not evidence of
   quality or permission to copy code/assets.
4. **Inference benchmarking** — optionally compare reference models through
   external inference services. Review provider terms, data handling, account
   eligibility and possible costs; never send private data.
5. **Evaluation and experiment tracking** — create reproducible task suites,
   compare AURORA checkpoints with baselines, track latency/throughput/quality,
   and publish transparent evaluation cards.
6. **Remote compute jobs** — potentially run isolated smoke tests and approved
   experiments on remote CPU/GPU hardware. This is pay-as-you-go and remains
   disabled until explicit operator approval, budget caps and runtime limits.
7. **Artifact versioning and sharing** — store reviewed model/tokenizer
   artifacts with immutable revisions, configs, model cards and reproducibility
   metadata. AURORA's own repository remains its canonical project record.
8. **Documentation and collaboration** — follow upstream docs, issues and
   releases while preserving attribution and license notices.

## Generate the capability report

```bash
python scripts/report_huggingface_ecosystem.py \
  --catalog configs/aurora-huggingface-ecosystem.json \
  --output reports/huggingface-ecosystem-report.json
```

The report is an inventory and integration plan, not an execution engine. It
makes no remote API calls, downloads no models, launches no Jobs, changes no
weights and grants no training approval.

## Approval boundaries

- Model code, model weights, datasets and demo assets have separate license
  and provenance questions.
- Pin exact upstream revisions and record the source URL and commit.
- Run security and compatibility checks before adopting third-party code.
- Use fixed, contamination-aware evaluation sets and report uncertainty.
- External inference must be opt-in and must not receive private data.
- Remote Jobs can incur charges; they require a separate, explicit cost review.
- Never use an external checkpoint as AURORA's own foundation weights without
  a documented research decision and explicit authorization.
