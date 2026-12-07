"""Reproducible, plan-only data-mixture experiments for AURORA.

Writes weighted manifest variants and exact experiment receipts. Never starts
training, changes rights status, or modifies source data.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

class MixtureExperimentError(ValueError):
    """Raised when experiment inputs cannot be fingerprinted safely."""

def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _group_value(row: dict[str, Any], strategy: str) -> str:
    if strategy == "language_balanced":
        value = row.get("language") or row.get("language_code") or "und"
    elif strategy == "source_balanced":
        value = row.get("source") or row.get("provider") or row.get("source_id") or "unknown"
    elif strategy == "subject_balanced":
        value = row.get("subject") or row.get("subject_id") or row.get("domain")
        if isinstance(value, list):
            value = value[0] if value else None
        value = value or "unclassified"
    else:
        raise MixtureExperimentError(f"Unknown mixture strategy: {strategy}")
    return value.strip() if isinstance(value, str) and value.strip() else "unclassified"

def _balanced_weights(rows: list[dict[str, Any]], strategy: str, max_weight: float) -> list[float]:
    """Return inverse-frequency weights with mean 1 and a hard upper bound.

    A scalar is found by bisection so clipping does not require a final
    renormalization that could silently violate max_weight.
    """
    if not rows:
        raise MixtureExperimentError("Cannot balance an empty training split.")
    groups = [_group_value(row, strategy) for row in rows]
    counts = Counter(groups)
    raw = [1.0 / counts[group] for group in groups]
    target = 1.0
    low, high = 0.0, max_weight / min(raw)
    for _ in range(100):
        scale = (low + high) / 2.0
        mean = sum(min(max_weight, scale * value) for value in raw) / len(raw)
        if mean < target:
            low = scale
        else:
            high = scale
    weights = [min(max_weight, ((low + high) / 2.0) * value) for value in raw]
    # Floating-point tolerance only; do not renormalize and break the cap.
    if abs(sum(weights) / len(weights) - 1.0) > 1e-9 or max(weights) > max_weight + 1e-9:
        raise MixtureExperimentError("Could not satisfy mean-one and maximum-weight constraints.")
    return weights

def build_mixture_experiments(*, manifest_path: str | Path, output_dir: str | Path,
                              seed: int = 42, max_weight: float = 10.0,
                              training: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create uniform/language/source/subject-balanced weighted manifest variants."""
    source_path = Path(manifest_path)
    try:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MixtureExperimentError(f"Cannot read source manifest: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
        raise MixtureExperimentError("Manifest must be an object containing a samples list.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise MixtureExperimentError("seed must be a non-negative integer.")
    if isinstance(max_weight, bool) or not isinstance(max_weight, (int, float)) or not math.isfinite(float(max_weight)) or max_weight < 1:
        raise MixtureExperimentError("max_weight must be finite and at least 1.")
    rows = payload["samples"]
    if not rows or any(not isinstance(row, dict) or not isinstance(row.get("sample_id"), str) for row in rows):
        raise MixtureExperimentError("Every manifest sample must be an object with a sample_id.")
    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise MixtureExperimentError("Manifest contains duplicate sample_id values.")
    train_rows = [row for row in rows if row.get("split") == "train"]
    if not train_rows:
        raise MixtureExperimentError("Manifest has no training samples.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    source_sha = _sha256(source_path.read_bytes())
    hyperparameters = training or {
        "max_steps": 1000, "eval_interval": 100, "eval_batches": 8,
        "batch_size": 1, "gradient_accumulation": 32,
        "learning_rate": 0.0003, "min_learning_rate": 0.00003,
        "warmup_steps": 100, "weight_decay": 0.1, "gradient_clip": 1.0,
    }
    experiments = []
    for strategy in ("uniform", "language_balanced", "source_balanced", "subject_balanced"):
        if strategy == "uniform":
            train_weights = [1.0] * len(train_rows)
            group_count = len({_group_value(row, "language_balanced") for row in train_rows})
        else:
            groups = [_group_value(row, strategy) for row in train_rows]
            group_count = len(set(groups))
            if strategy == "subject_balanced" and all(group == "unclassified" for group in groups):
                experiments.append({"strategy": strategy, "status": "skipped",
                                     "reason": "No subject, subject_id or domain metadata is present."})
                continue
            train_weights = _balanced_weights(train_rows, strategy, float(max_weight))
        weights_by_id = {row["sample_id"]: weight for row, weight in zip(train_rows, train_weights)}
        variant = json.loads(json.dumps(payload))
        for row in variant["samples"]:
            row["sampling_weight"] = float(weights_by_id.get(row["sample_id"], 1.0))
        strategy_dir = output / strategy
        strategy_dir.mkdir(parents=True, exist_ok=True)
        manifest_out = strategy_dir / "dataset-manifest.json"
        manifest_out.write_text(json.dumps(variant, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        config = {
            "schema_version": 1, "strategy": strategy, "seed": seed,
            "source_manifest_sha256": source_sha,
            "variant_manifest_sha256": _sha256(manifest_out.read_bytes()),
            "dataset_fingerprint": payload.get("dataset_fingerprint"),
            "tokenizer_sha256": payload.get("tokenizer_sha256"),
            "training": hyperparameters,
            "sampling_unit": "training_documents_with_replacement",
            "group_count": group_count, "train_document_count": len(train_rows),
            "weight_summary": {"min": min(train_weights), "max": max(train_weights),
                               "mean": sum(train_weights) / len(train_weights),
                               "maximum_weight_limit": float(max_weight)},
            "execution_status": "planned_not_started",
            "rights_note": "Inherits the source manifest's externally verified rights receipt; planning grants no rights.",
        }
        config["experiment_id"] = _sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode())
        (strategy_dir / "experiment.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        experiments.append({"strategy": strategy, "status": "planned",
                            "experiment_id": config["experiment_id"],
                            "manifest": f"{strategy}/dataset-manifest.json",
                            "config": f"{strategy}/experiment.json"})
    plan = {
        "schema_version": 1, "status": "plans_created_not_executed",
        "source_manifest_sha256": source_sha,
        "dataset_fingerprint": payload.get("dataset_fingerprint"),
        "tokenizer_sha256": payload.get("tokenizer_sha256"), "seed": seed,
        "experiments": experiments,
        "comparison_guidance": "Use identical model/tokenizer/training hyperparameters and seed across strategies. Compare repeated seeds before drawing conclusions; validation loss alone does not establish capability or global knowledge quality.",
    }
    (output / "experiment-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Prepared dataset manifest.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-weight", type=float, default=10.0)
    args = parser.parse_args()
    plan = build_mixture_experiments(manifest_path=args.manifest, output_dir=args.output_dir,
                                     seed=args.seed, max_weight=args.max_weight)
    print(json.dumps(plan, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
