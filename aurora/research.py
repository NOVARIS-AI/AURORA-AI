"""Research benchmark and experiment registry for AURORA.

The suite deliberately reports narrow language-modelling measurements. It
does not convert perplexity into an intelligence score.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from aurora import AuroraTransformer, ByteTokenizer, ModelConfig
from aurora.evaluation import evaluate_next_token_loss

RESEARCH_SCHEMA_VERSION = 1
TOKENIZER_NAME = "utf8-byte-v1"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unigram_loss(training_tokens: torch.Tensor, evaluation_tokens: torch.Tensor, block_size: int) -> float:
    """Add-one-smoothed unigram baseline over the exact targets scored by the model."""
    if training_tokens.ndim != 1 or evaluation_tokens.ndim != 1:
        raise ValueError("Training and evaluation tokens must be one-dimensional")
    if evaluation_tokens.numel() <= block_size:
        raise ValueError("Evaluation corpus must contain more tokens than block_size")
    counts = torch.bincount(training_tokens, minlength=256).to(torch.float64)
    denominator = float(training_tokens.numel() + 256)
    probabilities = (counts + 1.0) / denominator
    targets = evaluation_tokens[block_size:]
    return float(-torch.log(probabilities[targets]).mean().item())


def run_benchmark(
    checkpoint_path: str | Path,
    training_data_path: str | Path,
    evaluation_data_path: str | Path,
    batch_size: int = 16,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Evaluate one checkpoint against uniform and train-unigram baselines."""
    checkpoint_path = Path(checkpoint_path)
    training_data_path = Path(training_data_path)
    evaluation_data_path = Path(evaluation_data_path)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    selected_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(checkpoint_path, map_location=selected_device, weights_only=True)
    config = ModelConfig.from_dict(checkpoint["model_config"])

    training_raw = training_data_path.read_bytes()
    evaluation_raw = evaluation_data_path.read_bytes()
    training_hash = hashlib.sha256(training_raw).hexdigest()
    evaluation_hash = hashlib.sha256(evaluation_raw).hexdigest()
    checkpoint_training_hash = checkpoint.get("training_data_sha256")
    if checkpoint_training_hash and checkpoint_training_hash != training_hash:
        raise ValueError("The supplied training corpus does not match the checkpoint training-data hash")
    if training_hash == evaluation_hash:
        raise ValueError("Training and evaluation corpora must be different files with different content")
    if checkpoint_training_hash and checkpoint_training_hash == evaluation_hash:
        raise ValueError("Evaluation corpus matches the checkpoint's training corpus")

    tokenizer = ByteTokenizer()
    training_tokens = torch.tensor(tokenizer.encode(training_raw.decode("utf-8")), dtype=torch.long)
    evaluation_tokens = torch.tensor(tokenizer.encode(evaluation_raw.decode("utf-8")), dtype=torch.long)
    model = AuroraTransformer(config).to(selected_device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model_loss, target_count = evaluate_next_token_loss(
        model, evaluation_tokens, config.block_size, selected_device, batch_size
    )

    uniform_loss = math.log(config.vocab_size)
    unigram_loss = _unigram_loss(training_tokens, evaluation_tokens, config.block_size)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    model_hash = sha256_file(checkpoint_path)

    def improvement(reference: float, measured: float) -> float:
        return (reference - measured) / reference * 100.0 if reference > 0 else 0.0

    return {
        "schema_version": RESEARCH_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "aurora-byte-lm-v1",
        "tokenizer": TOKENIZER_NAME,
        "model": {
            "name": "AuroraTransformer",
            "config": config.to_dict(),
            "unique_parameter_count": parameter_count,
            "checkpoint_sha256": model_hash,
            "checkpoint_steps": checkpoint.get("steps"),
            "seed": checkpoint.get("seed"),
        },
        "data": {
            "training_sha256": training_hash,
            "evaluation_sha256": evaluation_hash,
            "training_bytes": len(training_raw),
            "evaluation_bytes": len(evaluation_raw),
            "scored_next_byte_targets": target_count,
            "training_provenance": checkpoint.get("data_provenance", "not recorded in checkpoint"),
        },
        "metrics": {
            "model_loss_nats_per_byte": model_loss,
            "model_perplexity": math.exp(model_loss) if model_loss < 700 else None,
            "uniform_loss_nats_per_byte": uniform_loss,
            "training_unigram_loss_nats_per_byte": unigram_loss,
            "improvement_vs_uniform_percent": improvement(uniform_loss, model_loss),
            "improvement_vs_training_unigram_percent": improvement(unigram_loss, model_loss),
        },
        "execution": {
            "device": str(selected_device),
            "batch_size": batch_size,
            "external_provider_api_used": False,
        },
        "interpretation": (
            "This is a narrow byte-level next-token benchmark. It measures predictive "
            "fit on this evaluation corpus, not general intelligence, reasoning, factuality, "
            "or tool-use ability."
        ),
    }


def append_experiment(record: dict[str, Any], registry_path: str | Path) -> None:
    """Append one complete JSON record to a local JSONL research registry."""
    if record.get("schema_version") != RESEARCH_SCHEMA_VERSION:
        raise ValueError("Unsupported research record schema_version")
    if "metrics" not in record or "data" not in record or "model" not in record:
        raise ValueError("Research record is missing required sections")
    path = Path(registry_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def load_experiments(registry_path: str | Path) -> list[dict[str, Any]]:
    path = Path(registry_path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL record at line {line_number}: {exc}") from exc
        if record.get("schema_version") != RESEARCH_SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version at line {line_number}")
        records.append(record)
    return records


def render_comparison_report(records: list[dict[str, Any]]) -> str:
    """Create a Markdown report; only compare records with matching eval data/tokenizer."""
    if not records:
        return "# AURORA Research Report\n\nNo benchmark records found.\n"

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in records:
        key = (
            record.get("data", {}).get("evaluation_sha256", "unknown"),
            record.get("tokenizer", "unknown"),
        )
        groups.setdefault(key, []).append(record)

    lines = [
        "# AURORA Research Report",
        "",
        f"Benchmark records: **{len(records)}**",
        "",
        "> Scores are comparable only within a group that uses the same evaluation-data hash and tokenizer. "
        "These measurements are not general-intelligence scores.",
        "",
    ]
    for index, ((evaluation_hash, tokenizer), group) in enumerate(groups.items(), start=1):
        lines.extend([
            f"## Comparison group {index}",
            "",
            f"- Evaluation SHA-256: `{evaluation_hash}`",
            f"- Tokenizer: `{tokenizer}`",
            "",
            "| Model configuration | Parameters | Loss (nats/byte) | Perplexity | vs uniform | vs unigram |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        ordered = sorted(group, key=lambda item: item["metrics"]["model_loss_nats_per_byte"])
        for record in ordered:
            config = record["model"]["config"]
            label = f"d={config['d_model']}, heads={config['n_heads']}, layers={config['n_layers']}, ctx={config['block_size']}"
            metrics = record["metrics"]
            perplexity = metrics.get("model_perplexity")
            perplexity_text = f"{perplexity:.4f}" if perplexity is not None else "overflow"
            lines.append(
                f"| {label} | {record['model']['unique_parameter_count']:,} | "
                f"{metrics['model_loss_nats_per_byte']:.6f} | {perplexity_text} | "
                f"{metrics['improvement_vs_uniform_percent']:.2f}% | "
                f"{metrics['improvement_vs_training_unigram_percent']:.2f}% |"
            )
        lines.append("")
    lines.extend([
        "## Reading this report",
        "",
        "- Lower held-out loss is better for this exact byte-token prediction task.",
        "- Parameter count is the number of unique parameters (tied weights are counted once).",
        "- A result is not evidence of broad reasoning or factual knowledge.",
        "- Inspect dataset provenance and possible overlap before drawing conclusions.",
        "",
    ])
    return "\n".join(lines)
