# AURORA model scale roadmap

## The target is an independent assistant, not a copied checkpoint

AURORA must develop its own tokenizer, data pipeline, architecture, training runs,
evaluation suites and deployment stack. The exact internal size and training
recipe of GPT-6 are not public specifications, so this project must not claim
to reproduce GPT-6 or infer its parameter count.

The current 70,405,120-parameter decoder is a first engineering backbone. It
is randomly initialized until a separately rights-cleared training run occurs.
It is not close to a frontier assistant by parameter count, data volume,
training compute, or demonstrated capability.

## Scale in the right order

1. **Text data foundation:** broaden source diversity and language coverage;
   preserve provenance, revisions, licence notices, uncertainty, contradictions,
   and quality labels. Metadata-only records are discovery leads, not text
   training tokens.
2. **Tokenizer:** evaluate a multilingual subword tokenizer against byte-v1.
   Keep byte-v1 compatibility until a new tokenizer has its own versioned
   vocabulary, reversible encoding tests, and dataset migration plan.
3. **Data qualification:** deduplicate at document and near-duplicate levels;
   retain disputed/false/low-quality material in labelled knowledge storage;
   independently gate training on exact-sample rights, privacy, safety,
   provenance and quality.
4. **70M engineering phase:** validate the end-to-end trainer, checkpointing,
   data loading, held-out loss, and evaluation on a sufficiently large,
   qualified corpus. Small smoke tests do not count as pretraining.
5. **Larger model experiments:** only after the 70M system demonstrates stable
   held-out improvements and hardware is measured, benchmark progressively
   larger architectures (for example, 350M, then around 1B parameters).
   Parameter targets are experiments, not promises or fixed launch dates.
6. **Distributed training:** multi-GPU or multi-node training, checkpoint
   sharding, fault recovery, optimizer-state management, data parallelism and
   measured throughput become mandatory as model size grows.
7. **Assistant capability:** instruction tuning, preference/alignment work,
   tool use, retrieval, long-context evaluation, safety testing and domain
   benchmarks are separate stages after base pretraining.

## Data and compute reality

A common rough planning heuristic for dense language models is on the order
of 20 training tokens per parameter. It is not a law, and optimal compute/data
trade-offs vary. Under that rough heuristic:

| Model size | Illustrative token scale |
| --- | ---: |
| 70M | 1.4B tokens |
| 350M | 7B tokens |
| 1B | 20B tokens |
| 3B | 60B tokens |
| 7B | 140B tokens |

These figures are not a claim that this project has that data or compute.
AURORA currently uses byte-v1, where one UTF-8 byte is one token; byte-token
counts are not directly comparable with subword-token counts from modern
language models. A tokenizer change will change the accounting.

The present GitHub Actions workflows are for bounded collection, tests,
preflight and small engineering checks. GitHub-hosted CI is not a substitute
for a sustained distributed GPU training cluster. Free notebook runtimes are
ephemeral and quota-limited. A frontier-scale effort would require substantial
rights-cleared data, reliable multi-GPU compute, storage, networking, power,
monitoring and long-running operations.

## Data-source policy

- Prefer official APIs, published dumps and source-controlled download routes.
- Publicly readable does not mean licensed for model training.
- Preserve each source's own terms; do not flatten mixed licences into one
  blanket approval.
- Europe PMC articles are staged only after exact metadata/XML licence match;
  they remain unapproved candidates until separate rights and privacy review.
- OpenStax textbooks are CC BY-NC-SA, not a blanket commercial-use corpus;
  they must not be silently treated as unrestricted training material.
- Project Gutenberg items require item-level and jurisdiction-aware checks;
  a catalogue entry is not blanket proof of worldwide public-domain status.
- Keep metadata-only scholarly records for discovery, but never count them as
  full-text training volume.
- Never use ChatGPT-generated answers or labels as AURORA's competing-model
  pretraining data.

## Current verified starting point

The latest expanded CC0 Wikidata artifact contained 736 records and 886,552
bytes of actual training text. Its exact-hash preflight passed, but its quality
audit correctly classified it as suitable only for a small engineering
experiment because it is below the 10 MB volume gate. The archive is larger
because it also contains manifests, reports and structured metadata sidecars.

The next milestone is a much larger multi-source text snapshot with measured
unique text bytes, document counts, source/language diversity, exact duplicate
rates, and a separate rights/privacy/safety readiness report. No model weights
should change merely because collection completed successfully.
