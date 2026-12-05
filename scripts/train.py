"""Train AURORA with a held-out validation split and reproducible records."""

import argparse
import hashlib
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from aurora import AuroraTransformer, ByteTokenizer, ModelConfig
from aurora.config import load_training_config
from aurora.data import split_tokens
from aurora.dataset_audit import audit_text_corpus
from aurora.learning_gate import LearningGateError, verify_learning_gate_approval


def get_batch(
    tokens: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = tokens.numel() - block_size - 1
    if max_start < 0:
        raise ValueError("Token split is too short for the selected block_size.")
    starts = torch.randint(0, max_start + 1, (batch_size,))
    x = torch.stack(
        [tokens[int(start) : int(start) + block_size] for start in starts]
    )
    y = torch.stack(
        [tokens[int(start) + 1 : int(start) + block_size + 1] for start in starts]
    )
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: AuroraTransformer,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
    batches: int,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    results: dict[str, float] = {}
    try:
        for name, tokens in (("train", train_tokens), ("validation", val_tokens)):
            losses = []
            for _ in range(batches):
                x, y = get_batch(tokens, batch_size, block_size, device)
                _, loss = model(x, y)
                assert loss is not None
                losses.append(float(loss.item()))
            results[name] = sum(losses) / len(losses)
    finally:
        model.train(was_training)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Optional JSON experiment config; command-line flags override it")
    parser.add_argument("--data", required=True, help="UTF-8 plain-text corpus you are permitted to use")
    parser.add_argument("--aaia-gate-report", required=True, help="AAIA report approving this exact training file hash")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default="checkpoints/aurora-0.1.pt")
    parser.add_argument("--experiment", default="experiments/latest.json")
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--data-source", default="unspecified")
    parser.add_argument("--data-license", default="unspecified")
    parser.add_argument("--data-permission", default="unspecified")
    parser.add_argument(
        "--require-complete-provenance",
        action="store_true",
        help="Stop before training if source, licence, or permission details are missing",
    )
    preliminary, _ = parser.parse_known_args()
    if preliminary.config:
        try:
            parser.set_defaults(**load_training_config(preliminary.config))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
    args = parser.parse_args()

    if min(args.steps, args.batch_size, args.eval_interval, args.eval_batches) < 1:
        parser.error("steps, batch-size, eval-interval, and eval-batches must be positive")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if not 0.05 <= args.validation_fraction <= 0.5:
        parser.error("--validation-fraction must be between 0.05 and 0.5")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_path = Path(args.data)
    try:
        dataset_audit = audit_text_corpus(
            data_path,
            source=args.data_source,
            license_name=args.data_license,
            permission_basis=args.data_permission,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if dataset_audit["empty_corpus"]:
        parser.error("Training corpus contains no non-whitespace text.")
    if args.require_complete_provenance and not dataset_audit["provenance"]["fields_complete"]:
        parser.error(
            "Dataset provenance is incomplete. Supply --data-source, --data-license, "
            "and --data-permission, then review the original terms before training."
        )

    raw = data_path.read_bytes()
    data_hash = hashlib.sha256(raw).hexdigest()
    try:
        verify_learning_gate_approval(
            args.aaia_gate_report,
            kind="traditional_training_data",
            content_sha256=data_hash,
        )
    except LearningGateError as exc:
        parser.error(str(exc))
    token_ids = ByteTokenizer().encode(raw.decode("utf-8"))
    config = ModelConfig(
        vocab_size=args.vocab_size,
        block_size=args.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    )
    all_tokens = torch.tensor(token_ids, dtype=torch.long)
    train_tokens, val_tokens = split_tokens(
        all_tokens, args.validation_fraction, config.block_size
    )

    model = AuroraTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    started_at = datetime.now(timezone.utc)
    started_clock = time.time()
    history: list[dict[str, float | int]] = []

    for step in range(1, args.steps + 1):
        x, y = get_batch(train_tokens, args.batch_size, config.block_size, device)
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if step == 1 or step % args.eval_interval == 0 or step == args.steps:
            metrics = estimate_loss(
                model,
                train_tokens,
                val_tokens,
                args.batch_size,
                config.block_size,
                device,
                args.eval_batches,
            )
            record = {"step": step, **metrics}
            history.append(record)
            print(
                f"step {step:>6}/{args.steps} | "
                f"train {metrics['train']:.4f} | validation {metrics['validation']:.4f}"
            )

    elapsed = time.time() - started_clock
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_config": config.to_dict(),
        "model_state_dict": model.cpu().state_dict(),
        "seed": args.seed,
        "steps": args.steps,
        "training_data_sha256": data_hash,
        "training_data_bytes": len(raw),
        "dataset_audit": dataset_audit,
        "data_provenance": {
            "source": args.data_source,
            "license": args.data_license,
            "permission": args.data_permission,
            "complete": all(
                value.strip().lower() not in {"", "unspecified", "unknown"}
                for value in (args.data_source, args.data_license, args.data_permission)
            ),
        },
        "train_token_count": int(train_tokens.numel()),
        "validation_token_count": int(val_tokens.numel()),
        "final_metrics": history[-1],
        "source_revision": os.environ.get("GITHUB_SHA", "unknown"),
    }
    torch.save(checkpoint, checkpoint_path)

    provenance_complete = all(
        value.strip().lower() not in {"", "unspecified", "unknown"}
        for value in (args.data_source, args.data_license, args.data_permission)
    )
    if not provenance_complete:
        print(
            "WARNING: dataset provenance is incomplete. Do not publish this run "
            "as a rights-cleared training result until source, licence, and "
            "permission are documented."
        )

    experiment = {
        "project": "AURORA",
        "version": "0.1",
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": checkpoint["source_revision"],
        "data_file_name": data_path.name,
        "data_sha256": data_hash,
        "data_bytes": len(raw),
        "dataset_audit": dataset_audit,
        "data_provenance": {
            "source": args.data_source,
            "license": args.data_license,
            "permission": args.data_permission,
            "complete": provenance_complete,
        },
        "seed": args.seed,
        "device": str(device),
        "model_config": config.to_dict(),
        "training": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "validation_fraction": args.validation_fraction,
            "elapsed_seconds": round(elapsed, 2),
        },
        "metrics_history": history,
        "checkpoint_path": str(checkpoint_path),
        "provider_api_used": False,
    }
    experiment_path = Path(args.experiment)
    experiment_path.parent.mkdir(parents=True, exist_ok=True)
    experiment_path.write_text(
        json.dumps(experiment, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved experiment record: {experiment_path}")
    print("No external AI-provider API was used.")


if __name__ == "__main__":
    main()
