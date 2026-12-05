"""Supervised fine-tuning of AURORA on assistant dialogue examples.

Input files are JSONL conversations. Only assistant response bytes are
optimised; user messages provide context. No provider API is called.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from aurora import AuroraTransformer, ModelConfig
from aurora.learning_gate import LearningGateError, verify_learning_gate_approval
from aurora.conversations import (
    eligible_chat_starts,
    evaluate_chat_loss,
    get_chat_batch,
    load_chat_corpus,
    validate_disjoint_conversations,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--train-data", required=True, help="JSONL user/assistant conversations")
    parser.add_argument("--aaia-gate-report", required=True, help="AAIA report approving this exact training file hash")
    parser.add_argument("--eval-data", required=True, help="Separate held-out JSONL conversations")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--checkpoint", default="checkpoints/aurora-chat-0.1.pt")
    parser.add_argument("--experiment", default="experiments/chat-finetune-latest.json")
    parser.add_argument("--data-source", default="unspecified")
    parser.add_argument("--data-license", default="unspecified")
    parser.add_argument("--data-permission", default="unspecified")
    args = parser.parse_args()

    if min(args.steps, args.batch_size, args.eval_interval) < 1:
        parser.error("steps, batch-size, and eval-interval must be positive")
    if args.learning_rate <= 0:
        parser.error("learning-rate must be positive")

    base_path = Path(args.base_checkpoint)
    train_path = Path(args.train_data)
    eval_path = Path(args.eval_data)
    if not base_path.is_file() or not train_path.is_file() or not eval_path.is_file():
        parser.error("Base checkpoint, training corpus, and evaluation corpus must exist")
    train_hash = sha256_file(train_path)
    eval_hash = sha256_file(eval_path)
    try:
        verify_learning_gate_approval(
            args.aaia_gate_report,
            kind="traditional_training_data",
            content_sha256=train_hash,
        )
    except LearningGateError as exc:
        parser.error(str(exc))
    if train_hash == eval_hash:
        parser.error("Training and evaluation conversation files must have different content")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        train_tokens, train_mask = load_chat_corpus(train_path)
        eval_tokens, eval_mask = load_chat_corpus(eval_path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    checkpoint = torch.load(base_path, map_location=device, weights_only=True)
    config = ModelConfig.from_dict(checkpoint["model_config"])
    train_starts = eligible_chat_starts(train_mask, config.block_size)
    model = AuroraTransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    history: list[dict[str, float | int]] = []
    started = datetime.now(timezone.utc)
    clock = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        inputs, targets = get_chat_batch(
            train_tokens, train_mask, train_starts,
            args.batch_size, config.block_size, device,
        )
        _, loss = model(inputs, targets)
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError("Fine-tuning produced a non-finite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            validation_loss, target_count = evaluate_chat_loss(
                model, eval_tokens, eval_mask, config.block_size, device,
            )
            record = {
                "step": step,
                "validation_assistant_loss_nats_per_byte": validation_loss,
                "validation_assistant_targets": target_count,
            }
            history.append(record)
            print(
                f"step {step:>6}/{args.steps} | "
                f"validation assistant loss {validation_loss:.4f} nats/byte"
            )

    elapsed = time.time() - clock
    provenance = {
        "source": args.data_source,
        "license": args.data_license,
        "permission": args.data_permission,
    }
    provenance["complete"] = all(
        str(value).strip().lower() not in {"", "unspecified", "unknown"}
        for key, value in provenance.items()
    )
    output_path = Path(args.checkpoint)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "model_config": config.to_dict(),
        "model_state_dict": model.cpu().state_dict(),
        "base_checkpoint_sha256": sha256_file(base_path),
        "chat_training_data_sha256": train_hash,
        "chat_validation_data_sha256": eval_hash,
        "chat_training_data_provenance": provenance,
        "fine_tuning_steps": args.steps,
        "base_pretraining_steps": checkpoint.get("steps"),
        "seed": args.seed,
        "final_metrics": history[-1],
        "training_method": "assistant-only byte-level supervised fine-tuning",
    }
    torch.save(result, output_path)

    experiment = {
        "project": "AURORA",
        "method": result["training_method"],
        "started_at_utc": started.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_checkpoint_sha256": result["base_checkpoint_sha256"],
        "training_data_sha256": train_hash,
        "validation_data_sha256": eval_hash,
        "training_data_provenance": provenance,
        "seed": args.seed,
        "device": str(device),
        "model_config": config.to_dict(),
        "training": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "elapsed_seconds": round(elapsed, 2),
        },
        "metrics_history": history,
        "checkpoint_path": str(output_path),
        "external_provider_api_used": False,
    }
    experiment_path = Path(args.experiment)
    experiment_path.parent.mkdir(parents=True, exist_ok=True)
    experiment_path.write_text(json.dumps(experiment, indent=2) + "\n", encoding="utf-8")
    if not provenance["complete"]:
        print("WARNING: conversation dataset provenance is incomplete; do not publish this as a rights-cleared training result.")
    print(f"Saved chat fine-tuned checkpoint: {output_path}")
    print(f"Saved experiment record: {experiment_path}")
    print("No external AI-provider API was used.")


if __name__ == "__main__":
    main()
