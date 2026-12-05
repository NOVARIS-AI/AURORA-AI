"""Run controlled architecture sweeps using the existing AURORA training stack.

This runner keeps the corpus, seed, optimiser settings, batch size and step
budget fixed while varying only the supplied model configurations. It does
not claim that a sweep is compute-matched: wider/deeper models cost more.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from aurora.research import append_experiment, run_benchmark
from aurora.learning_gate import LearningGateError, verify_learning_gate_approval


def config_label(path: str | Path) -> str:
    """Return a filesystem-safe, stable label for a configuration file."""
    stem = Path(path).stem.lower()
    label = re.sub(r"[^a-z0-9_-]+", "-", stem).strip("-")
    if not label:
        raise ValueError(f"Cannot derive an experiment label from {path!s}")
    return label


def run_architecture_sweep(
    training_data: str | Path,
    evaluation_data: str | Path,
    config_paths: list[str | Path],
    output_dir: str | Path = "experiments/architecture-lab",
    registry_path: str | Path = "experiments/architecture-lab/research.jsonl",
    steps: int = 1000,
    batch_size: int = 8,
    seed: int = 42,
    learning_rate: float = 3e-4,
    data_source: str = "unspecified",
    data_license: str = "unspecified",
    data_permission: str = "unspecified",
    aaia_gate_report_path: str | Path | None = None,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Train and benchmark each config under one shared experimental budget."""
    if not config_paths:
        raise ValueError("At least one --config is required")
    if min(steps, batch_size) < 1 or learning_rate <= 0:
        raise ValueError("steps and batch_size must be positive; learning_rate must be positive")

    train_path = Path(training_data)
    eval_path = Path(evaluation_data)
    if not train_path.is_file() or not eval_path.is_file():
        raise FileNotFoundError("Both training and evaluation corpus files must exist")
    train_hash = hashlib.sha256(train_path.read_bytes()).hexdigest()
    eval_hash = hashlib.sha256(eval_path.read_bytes()).hexdigest()
    if train_hash == eval_hash:
        raise ValueError("Training and evaluation corpora must have different content")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    labels = [config_label(path) for path in config_paths]
    if len(set(labels)) != len(labels):
        raise ValueError("Configuration filenames must have unique stems")
    if aaia_gate_report_path is None:
        raise ValueError("An AAIA learning-gate report is required before architecture-sweep training")
    try:
        verify_learning_gate_approval(
            str(aaia_gate_report_path),
            kind="traditional_training_data",
            content_sha256=train_hash,
        )
    except LearningGateError as exc:
        raise ValueError(str(exc)) from exc

    records: list[dict[str, Any]] = []
    for config_path, label in zip(config_paths, labels):
        config_file = Path(config_path)
        if not config_file.is_file():
            raise FileNotFoundError(f"Configuration not found: {config_file}")

        checkpoint = destination / f"{label}.pt"
        training_record = destination / f"{label}-training.json"
        command = [
            sys.executable, "scripts/train.py",
            "--config", str(config_file),
            "--data", str(train_path),
            "--aaia-gate-report", str(aaia_gate_report_path),
            "--steps", str(steps),
            "--batch-size", str(batch_size),
            "--seed", str(seed),
            "--learning-rate", str(learning_rate),
            "--checkpoint", str(checkpoint),
            "--experiment", str(training_record),
            "--data-source", data_source,
            "--data-license", data_license,
            "--data-permission", data_permission,
        ]
        subprocess.run(command, check=True)

        record = run_benchmark(
            checkpoint_path=checkpoint,
            training_data_path=train_path,
            evaluation_data_path=eval_path,
            device=device,
        )
        record["architecture_lab"] = {
            "label": label,
            "config_file": str(config_file),
            "config_sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
            "shared_seed": seed,
            "shared_steps": steps,
            "shared_batch_size": batch_size,
            "shared_learning_rate": learning_rate,
            "training_record": str(training_record),
            "warning": (
                "Equal steps and batch size do not equalise FLOPs or wall-clock "
                "compute. Compare runtime and parameter count before conclusions."
            ),
        }
        append_experiment(record, registry_path)
        records.append(record)
        print(
            f"[{label}] held-out loss="
            f"{record['metrics']['model_loss_nats_per_byte']:.6f} nats/byte; "
            f"parameters={record['model']['unique_parameter_count']:,}"
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--aaia-gate-report", required=True, help="AAIA report approving the exact training corpus hash")
    parser.add_argument("--config", action="append", dest="configs", required=True,
                        help="Repeat for each architecture JSON config")
    parser.add_argument("--output-dir", default="experiments/architecture-lab")
    parser.add_argument("--registry", default="experiments/architecture-lab/research.jsonl")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--data-source", default="unspecified")
    parser.add_argument("--data-license", default="unspecified")
    parser.add_argument("--data-permission", default="unspecified")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()

    try:
        records = run_architecture_sweep(
            training_data=args.train_data,
            evaluation_data=args.eval_data,
            config_paths=args.configs,
            output_dir=args.output_dir,
            registry_path=args.registry,
            steps=args.steps,
            batch_size=args.batch_size,
            seed=args.seed,
            learning_rate=args.learning_rate,
            data_source=args.data_source,
            data_license=args.data_license,
            data_permission=args.data_permission,
            aaia_gate_report_path=args.aaia_gate_report,
            device=args.device,
        )
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))

    print(f"Completed {len(records)} architecture experiment(s).")
    print(f"Registry: {args.registry}")
    print("Reminder: equal training steps are not equal compute budgets.")


if __name__ == "__main__":
    main()
