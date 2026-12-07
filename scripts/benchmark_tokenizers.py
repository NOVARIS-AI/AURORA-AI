"""Compare byte-v1 with an optional SentencePiece research tokenizer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.tokenizer_research import (
    benchmark_byte_tokenizer,
    benchmark_sentencepiece,
    benchmark_byte_tokenizer_by_language,
    benchmark_sentencepiece_by_language,
    train_sentencepiece,
)


def _decode_bounded_utf8(chunk: bytes) -> str:
    """Decode a bounded prefix, trimming only a partial trailing code point."""
    for trim in range(4):
        candidate = chunk[:len(chunk) - trim] if trim else chunk
        try:
            return candidate.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            if exc.end != len(candidate):
                raise
    raise UnicodeDecodeError("utf-8", chunk, 0, len(chunk), "could not decode bounded UTF-8 prefix")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True,
                        help="UTF-8 corpus file; repeat for multiple files.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-max-bytes", type=int, default=2_000_000)
    parser.add_argument("--jsonl", action="store_true",
                        help="Read JSONL records with explicit language and text fields.")
    parser.add_argument("--train-sentencepiece", action="store_true")
    parser.add_argument("--training-manifest")
    parser.add_argument("--corpus-root")
    parser.add_argument("--rights-report")
    parser.add_argument("--sentencepiece-model")
    parser.add_argument("--model-prefix", default="runs/tokenizer/aurora-spm")
    parser.add_argument("--tokenizer-receipt",
                        help="Optional path for the hash-bound tokenizer training receipt.")
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--model-type", choices=("unigram", "bpe", "char", "word"),
                        default="unigram")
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
        decoded = _decode_bounded_utf8(chunk)
        lines = decoded.splitlines()
        if args.jsonl:
            for line_number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    if line_number == len(lines) and consumed >= args.sample_max_bytes:
                        continue
                    raise ValueError(f"Invalid JSONL record in {name}:{line_number}") from exc
                if (not isinstance(record, dict)
                        or not isinstance(record.get("language"), str)
                        or not isinstance(record.get("text"), str)):
                    raise ValueError(
                        f"JSONL record in {name}:{line_number} needs string language and text fields."
                    )
                language = record["language"].strip()
                sample = record["text"]
                if language and sample:
                    language_samples.setdefault(language, []).append(sample)
                    texts.append(sample)
        else:
            samples = [line for line in lines if line]
            if samples:
                language_samples.setdefault("unspecified", []).extend(samples)
                texts.extend(samples)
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
        required = (args.training_manifest, args.corpus_root, args.rights_report)
        if any(value is None for value in required):
            parser.error("--train-sentencepiece requires --training-manifest, --corpus-root and --rights-report.")
        trained = train_sentencepiece(
            args.training_manifest, args.corpus_root, args.rights_report, args.model_prefix,
            vocab_size=args.vocab_size, model_type=args.model_type,
            receipt_path=args.tokenizer_receipt,
        )
        report["sentencepiece_training"] = trained
        model_path = trained["model"]
    if model_path:
        report["results"].append(benchmark_sentencepiece(model_path, texts))
        report["per_language_sentencepiece"] = benchmark_sentencepiece_by_language(
            model_path, language_samples
        )

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    destination.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
