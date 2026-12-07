"""Compare byte-v1 with an optional SentencePiece research tokenizer."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from aurora.tokenizer_research import benchmark_byte_tokenizer, benchmark_sentencepiece, train_sentencepiece

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="UTF-8 corpus file; repeat for multiple files.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-max-bytes", type=int, default=2_000_000)
    parser.add_argument("--train-sentencepiece", action="store_true")
    parser.add_argument("--sentencepiece-model")
    parser.add_argument("--model-prefix", default="runs/tokenizer/aurora-spm")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--model-type", choices=("unigram", "bpe", "char", "word"), default="unigram")
    args = parser.parse_args()
    if args.sample_max_bytes < 1:
        parser.error("--sample-max-bytes must be positive.")
    texts: list[str] = []
    consumed = 0
    for name in args.input:
        raw = Path(name).read_bytes()
        chunk = raw[:max(0, args.sample_max_bytes - consumed)]
        consumed += len(chunk)
        # The byte budget can end in the middle of a multibyte UTF-8 character.
        # Trim only an incomplete trailing code point; malformed interior bytes
        # still fail rather than being silently discarded.
        decoded = None
        for trim in range(4):
            try:
                decoded = chunk[:len(chunk) - trim if trim else len(chunk)].decode("utf-8", errors="strict")
                break
            except UnicodeDecodeError as exc:
                if exc.end != len(chunk):
                    raise
        if decoded is None:
            raise UnicodeDecodeError("utf-8", chunk, 0, len(chunk), "could not decode bounded UTF-8 prefix")
        texts.extend(line for line in decoded.splitlines() if line)
        if consumed >= args.sample_max_bytes:
            break
    if not texts:
        parser.error("Input files contain no non-empty UTF-8 text within the sample limit.")
    report = {
        "schema_version": 1,
        "purpose": "tokenizer_research_only_not_a_model_tokenizer_migration",
        "input_files": [str(Path(name)) for name in args.input],
        "sample_limit_utf8_bytes": args.sample_max_bytes,
        "sampled_utf8_bytes": consumed,
        "results": [benchmark_byte_tokenizer(texts)],
        "tokenizer_migration_authorized": False,
    }
    model_path = args.sentencepiece_model
    if args.train_sentencepiece:
        trained = train_sentencepiece(args.input, args.model_prefix, vocab_size=args.vocab_size, model_type=args.model_type)
        report["sentencepiece_training"] = trained
        model_path = trained["model"]
    if model_path:
        report["results"].append(benchmark_sentencepiece(model_path, texts))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    destination.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
