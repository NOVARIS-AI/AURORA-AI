"""Run rights-gated AURORA 70M byte-level text pretraining."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.text_pretraining import train_text_model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model-70m.json")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--corpus-root", required=True)
    parser.add_argument("--rights-report", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--gradient-accumulation", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-learning-rate", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume-from", default=None, help="Resume from an earlier aurora-70m-latest.pt checkpoint.")
    parser.add_argument("--tokenizer-model", default=None, help="SentencePiece .model file required for sentencepiece-v1 configs.")
    parser.add_argument("--allow-small-corpus-experiment", action="store_true", help="Permit a clearly labelled smoke test of at most 20 steps on a small corpus; not meaningful pretraining.")
    args = parser.parse_args()
    try:
        report = train_text_model(
            config_path=args.config,
            manifest_path=args.manifest,
            corpus_root=args.corpus_root,
            rights_report_path=args.rights_report,
            output_dir=args.output_dir,
            max_steps=args.max_steps,
            eval_interval=args.eval_interval,
            eval_batches=args.eval_batches,
            batch_size=args.batch_size,
            block_size=args.block_size,
            gradient_accumulation=args.gradient_accumulation,
            learning_rate=args.learning_rate,
            min_learning_rate=args.min_learning_rate,
            warmup_steps=args.warmup_steps,
            device_name=args.device,
            resume_from=args.resume_from,
            allow_small_corpus_experiment=args.allow_small_corpus_experiment,
            tokenizer_model_path=args.tokenizer_model,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "status": report["status"],
        "tokenizer": report["tokenizer"],
        "tokenizer_vocab_size": report["tokenizer_vocab_size"],
        "parameters": report["parameters"],
        "device": report["device"],
        "steps": report["steps"],
        "best_validation_loss": report["best_validation_loss"],
        "final_test_loss": report["final_test_loss"],
        "checkpoint": str(Path(args.output_dir) / report["checkpoint_best"]),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
