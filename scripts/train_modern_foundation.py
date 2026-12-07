"""Launch the rights-gated modern AURORA foundation-model trainer."""
from __future__ import annotations

import argparse
import json

from aurora.unified_training import train_modern_foundation_model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model-modern-70m-research.json")
    parser.add_argument("--tokenizer-model", required=True,
                        help="Versioned SentencePiece .model artifact; vocabulary must match config.")
    parser.add_argument("--tokenizer-receipt", required=True,
                        help="Hash-bound provenance receipt produced by the approved tokenizer training step.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--corpus-root", required=True)
    parser.add_argument("--rights-report", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume-from")
    parser.add_argument("--allow-small-corpus-experiment", action="store_true")
    args = parser.parse_args()
    report = train_modern_foundation_model(
        config_path=args.config, tokenizer_model_path=args.tokenizer_model,
        manifest_path=args.manifest, corpus_root=args.corpus_root,
        rights_report_path=args.rights_report, tokenizer_receipt_path=args.tokenizer_receipt,
        output_dir=args.output_dir,
        max_steps=args.max_steps, eval_interval=args.eval_interval,
        eval_batches=args.eval_batches, batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        learning_rate=args.learning_rate, min_learning_rate=args.min_learning_rate,
        warmup_steps=args.warmup_steps, weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip, seed=args.seed, device_name=args.device,
        resume_from=args.resume_from,
        allow_small_corpus_experiment=args.allow_small_corpus_experiment,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
