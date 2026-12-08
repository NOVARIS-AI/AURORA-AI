"""Launch the rights-gated modern AURORA foundation-model trainer."""
from __future__ import annotations

import argparse
import json
import os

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
    parser.add_argument("--hf-repo-id", help="Optional private Hugging Face model repo for resumable checkpoint uploads.")
    parser.add_argument("--hf-token-env", default="HF_TOKEN", help="Environment variable containing a write-scoped Hugging Face token.")
    args = parser.parse_args()
    checkpoint_callback = None
    hf_api = None
    if args.hf_repo_id:
        token = os.environ.get(args.hf_token_env)
        if not token:
            parser.error(f"Environment variable {args.hf_token_env} is required for Hugging Face checkpoint uploads.")
        try:
            from huggingface_hub import HfApi
        except ImportError:
            parser.error("Install huggingface_hub with the project's corpus extra before using --hf-repo-id.")
        hf_api = HfApi(token=token)
        hf_api.create_repo(repo_id=args.hf_repo_id, repo_type="model", private=True, exist_ok=True)
        repo_info = hf_api.repo_info(repo_id=args.hf_repo_id, repo_type="model")
        if not getattr(repo_info, "private", False):
            parser.error("Refusing checkpoint uploads: the target Hugging Face model repository is not private.")

        def checkpoint_callback(path, is_best, step):
            hf_api.upload_file(path_or_fileobj=str(path), path_in_repo="aurora-modern-latest.pt",
                               repo_id=args.hf_repo_id, repo_type="model",
                               commit_message=f"AURORA Foundation checkpoint at step {step}")
            if is_best:
                hf_api.upload_file(path_or_fileobj=str(path.parent / "aurora-modern-best.pt"),
                                   path_in_repo="aurora-modern-best.pt", repo_id=args.hf_repo_id,
                                   repo_type="model", commit_message=f"AURORA best checkpoint at step {step}")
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
        checkpoint_callback=checkpoint_callback,
    )
    if hf_api is not None:
        hf_api.upload_file(path_or_fileobj=str(args.output_dir + "/training-report.json"),
                           path_in_repo="training-report.json", repo_id=args.hf_repo_id,
                           repo_type="model", commit_message="AURORA Foundation training report")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
