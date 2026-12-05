# Tokenizer research: byte baseline versus subword candidates

## Current decision

Keep the UTF-8 byte tokenizer for the current foundation prototype. Do not silently replace it or add a tokenizer dependency before a controlled comparison.

The byte tokenizer has important prototype advantages:
- tiny, transparent implementation with no external vocabulary download;
- complete coverage of every valid UTF-8 input;
- no unknown-token problem;
- simple reproducibility and licensing/provenance story.

Its main cost is sequence inefficiency. Common words and multi-byte characters occupy several token positions, increasing context use, attention cost, and the number of prediction steps compared with a suitable subword vocabulary.

## Candidate research

Evaluate a trained subword tokenizer (for example, BPE or unigram) on the same permitted corpus used for tokenizer research. Do not assume an off-the-shelf tokenizer is automatically suitable for AURORA's data or languages.

Compare:
1. **Compression:** tokens per UTF-8 byte and tokens per representative document.
2. **Coverage:** round-trip exactness for multilingual text, code, punctuation, emoji and unusual strings.
3. **Context efficiency:** how much source text fits into the same context window.
4. **Training cost:** tokenizer training time, model vocabulary/embedding cost, and resulting sequence lengths.
5. **Model quality:** byte-normalised held-out likelihood or another carefully defined comparable metric. Raw token-level losses from different vocabularies are not directly comparable.
6. **Robustness:** behaviour on rare names, mixed scripts, malformed input and domain-shifted text.
7. **Operational cost:** dependency size, deterministic training, versioning, and licensing.

## Fair comparison protocol

- Use the same documented, permitted tokenizer-training corpus for all candidates.
- Keep a separate held-out corpus for compression and coverage measurements.
- Record corpus hashes, tokenizer version/configuration, vocabulary size, training time, and exact package versions.
- Train model candidates with declared compute/token budgets and report both token and byte counts.
- Compare downstream task quality and byte-normalised metrics; do not select by compression alone.
- Preserve the byte tokenizer as a reproducible baseline.

## Decision gate

Adopt a subword tokenizer only if measured context/training efficiency gains justify the added vocabulary, complexity, and dependency, while multilingual round-trip and downstream quality remain acceptable. A tokenizer change alters the model's vocabulary and embedding shapes, so it requires a new model configuration/checkpoint lineage; it is not a drop-in change to an existing byte-tokenized checkpoint.

## Current status

This is a research plan. No subword tokenizer has been trained or benchmarked in the repository yet.
