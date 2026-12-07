# AURORA tokenizer research protocol

## Baseline and candidates

Keep the repository ByteTokenizer (byte-v1, 256 IDs) as the compatibility baseline. Evaluate SentencePiece Unigram and BPE candidates, initially at 16K, 32K and 64K vocabularies. Byte fallback remains enabled so all UTF-8 input can be represented. Experiments use identity normalization and preserve whitespace.

The byte tokenizer is transparent, requires no downloaded vocabulary and covers all valid UTF-8. Its main cost is sequence inefficiency: common words and multi-byte characters use multiple token positions.

Install the optional dependency:

    python -m pip install -e ".[tokenization]"

## Reproducible commands

Benchmark byte-v1 only:

    python scripts/benchmark_tokenizers.py --input path/to/held-out-multilingual.txt --output runs/tokenizer/byte-v1-report.json

Train and benchmark a SentencePiece candidate:

    python scripts/benchmark_tokenizers.py --input path/to/held-out-multilingual.txt --train-sentencepiece --training-manifest path/to/rights-screened-manifest.json --corpus-root path/to/corpus --rights-report path/to/exact-sample-rights-receipt.json --model-type unigram --vocab-size 32000 --model-prefix runs/tokenizer/aurora-unigram-32k --output runs/tokenizer/unigram-32k-report.json

Benchmark an existing model using the same sample inputs:

    python scripts/benchmark_tokenizers.py --input path/to/held-out-multilingual.txt --sentencepiece-model runs/tokenizer/aurora-unigram-32k.model --output runs/tokenizer/comparison.json

The benchmark CLI is bounded by a configurable UTF-8 byte sample limit. Input files must be valid UTF-8. For tokenizer training, the CLI requires the same exact-hash corpus manifest and rights receipt used by model training; only the manifest training split is used to fit the vocabulary. The --input file remains the evaluation sample. Keep tokenizer-training data separate from held-out evaluation data.

## Required sample composition

Build versioned, permissioned evaluation samples covering languages and scripts, not only English. Include Latin diacritics and combining marks, Cyrillic, Greek, Arabic and other right-to-left scripts, Indic scripts, Ethiopic, CJK, Southeast Asian scripts, low-resource languages, code, identifiers, URLs, mathematical notation and scientific symbols.

Report metrics separately by language/script. A single aggregate compression figure can conceal severe regressions.

## Metrics

- UTF-8 bytes per token.
- Tokens per 1,000 Unicode characters.
- Exact round-trip rate.
- Vocabulary utilization and rare-token fragmentation for trained candidates.
- Code and mathematical expression efficiency.
- Per-language and per-script distribution.
- Training time and vocabulary/embedding parameter cost.
- Downstream model quality under matched training budgets.

Raw token-level losses from different vocabularies are not directly comparable. Use byte-normalised likelihood or other explicitly defined comparable metrics.

The current CLI reports baseline compression and round-trip metrics. It does not claim semantic quality, fairness or model capability from compression.

## Migration gate

A benchmark does not switch the model tokenizer. Migration requires a versioned tokenizer artifact, vocabulary checksum, new model configuration, data retokenization, compatibility documentation, regression tests and a matched training/evaluation comparison. Existing byte-v1 checkpoints remain tied to byte-v1.

## Current status

The benchmark harness and rights-gated optional SentencePiece training path have been implemented. No SentencePiece model has yet been trained or benchmarked on an approved corpus.
