"""Train a hash-bound SentencePiece tokenizer from the approved training split."""
from __future__ import annotations

import argparse
import json
from aurora.tokenizer_research import train_sentencepiece


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--corpus-root", required=True)
    parser.add_argument("--rights-report", required=True)
    parser.add_argument("--model-prefix", required=True)
    parser.add_argument("--vocab-size", type=int, default=32000)
    parser.add_argument("--model-type", choices=("unigram", "bpe", "char", "word"), default="unigram")
    parser.add_argument("--receipt", default=None)
    args = parser.parse_args()
    try:
        report = train_sentencepiece(
            args.manifest, args.corpus_root, args.rights_report, args.model_prefix,
            vocab_size=args.vocab_size, model_type=args.model_type,
            receipt_path=args.receipt,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
