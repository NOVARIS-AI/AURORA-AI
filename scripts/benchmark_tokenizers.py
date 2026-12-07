"""Compare byte-v1 with an optional SentencePiece research tokenizer."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from aurora.tokenizer_research import (benchmark_byte_tokenizer, benchmark_sentencepiece,\n    benchmark_byte_tokenizer_by_language, benchmark_sentencepiece_by_language, train_sentencepiece)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="UTF-8 corpus file; repeat for multiple files.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-max-bytes", type=int, default=2_000_000)\n    parser.add_argument("--jsonl", action="store_true", help="Read JSONL records with explicit language and text fields.")
    parser.add_argument("--train-sentencepiece", action="store_true")
    parser.add_argument("--sentencepiece-model")
    parser.add_argument("--model-prefix", default="runs/tokenizer/aurora-spm")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--model-type", choices=("unigram", "bpe", "char", "word"), default="unigram")
    args = parser.parse_args()
    if args.sample_max_bytes < 1:
        parser.error("--sample-max-bytes must be positive.")
    texts: list[str] = []
    language_samples: dict[str, list[str]] = {}
    consumed = 0
    for name in args.input:
        raw = Path(name).read_bytes()
        chunk = raw[:max(0, args.sample_max_bytes - consumed)]
        consumed += len(chunk)
        # Trim only an incomplete trailing UTF-8 code point. Invalid interior
        # bytes still raise instead of being silently discarded.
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
        if args.jsonl:
            for line_number, line in enumerate(decoded.splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    # A byte-bounded final partial line is ignored; malformed
                    # complete records remain hard errors.
                    if line_number == len(decoded.splitlines()) and consumed >= args.sample_max_bytes:
                        continue
                    raise ValueError(f"Invalid JSONL record in {name}:{line_number}") from exc
                if not isinstance(record, dict) or not isinstance(record.get("language"), str) or not isinstance(record.get("text"), str):
                    raise ValueError(f"JSONL record in {name}:{line_number} needs string language and text fields.")
                language = record["language"].strip()
                text = record["text"]
                if language and text:
                    language_samples.setdefault(language, []).append(text)
                    texts.append(text)
        else:
            lines = [line for line in decoded.splitlines() if line]
            if lines:
                language_samples.setdefault("unspecified", []).extend(lines)
                texts.extend(lines)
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
        "per_language_byte_v1": benchmark_byte_tokenizer_by_language(language_samples),
        "tokenizer_migration_authorized": False,
    }
    model_path = args.sentencepiece_model
    if args.train_sentencepiece:
        trained = train_sentencepiece(args.input, args.model_prefix, vocab_size=args.vocab_size, model_type=args.model_type)
        report["sentencepiece_training"] = trained
        model_path = trained["model"]
    if model_path:
        report["results"].append(benchmark_sentencepiece(model_path, texts))\n        report["per_language_sentencepiece"] = benchmark_sentencepiece_by_language(model_path, language_samples)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    destination.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
