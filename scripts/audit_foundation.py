"""Audit AURORA's base Transformer and compare its scale with published references.

This tool reports engineering integrity and optional held-out byte-level loss.
It does not claim capability from parameter count or random initialisation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from aurora.config import ModelConfig
from aurora.model import AuroraTransformer
from aurora.tokenizer import ByteTokenizer


def _load_state(model: AuroraTransformer, checkpoint: Path) -> None:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state = payload["model_state_dict"]
    elif isinstance(payload, dict) and "state_dict" in payload:
        state = payload["state_dict"]
    else:
        state = payload
    if not isinstance(state, dict):
        raise ValueError("Checkpoint must contain a model state dictionary.")
    model.load_state_dict(state, strict=True)


def _evaluate_bytes(model: AuroraTransformer, text: str, block_size: int) -> dict[str, Any]:
    data = torch.tensor(list(text.encode("utf-8")), dtype=torch.long)
    if data.numel() < 2:
        raise ValueError("Evaluation text must contain at least two UTF-8 bytes.")
    model.eval()
    losses: list[float] = []
    total_targets = 0
    with torch.no_grad():
        for start in range(0, data.numel() - 1, block_size):
            window = data[start : start + block_size + 1]
            if window.numel() < 2:
                continue
            inputs = window[:-1].unsqueeze(0)
            targets = window[1:].unsqueeze(0)
            _, loss = model(inputs, targets)
            if loss is None or not math.isfinite(float(loss.item())):
                raise RuntimeError("Model returned a non-finite evaluation loss.")
            losses.append(float(loss.item()) * targets.numel())
            total_targets += targets.numel()
    if total_targets == 0:
        raise ValueError("Evaluation text produced no target bytes.")
    mean_nll = sum(losses) / total_targets
    # A uniform byte predictor has exactly 8 bits per byte.
    return {
        "status": "measured",
        "target_bytes": total_targets,
        "mean_nats_per_byte": mean_nll,
        "bits_per_byte": mean_nll / math.log(2),
        "byte_perplexity": math.exp(min(mean_nll, 80.0)),
        "uniform_byte_baseline_bits_per_byte": 8.0,
        "below_uniform_byte_baseline": mean_nll / math.log(2) < 8.0,
        "metric_note": "Byte-level metric; not directly comparable with token-level perplexity from models using different tokenizers."
    }


def audit(
    *,
    config: ModelConfig,
    references_path: Path,
    checkpoint: Path | None = None,
    evaluation_text: Path | None = None,
) -> dict[str, Any]:
    torch.manual_seed(2026)
    model = AuroraTransformer(config)
    checkpoint_loaded = False
    if checkpoint is not None:
        _load_state(model, checkpoint)
        checkpoint_loaded = True

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    probe = torch.tensor([[65, 85, 82, 79]], dtype=torch.long)
    logits, loss = model(probe, torch.tensor([[85, 82, 79, 82]], dtype=torch.long))
    finite_forward = bool(torch.isfinite(logits).all().item() and loss is not None and torch.isfinite(loss).item())
    if not finite_forward:
        raise RuntimeError("Foundation forward-pass integrity check failed.")

    references = json.loads(references_path.read_text(encoding="utf-8"))
    reference_rows = []
    for item in references.get("references", []):
        params = int(item["parameters"])
        reference_rows.append({
            "name": item["name"],
            "model_id": item["model_id"],
            "published_parameters": params,
            "aurora_parameter_ratio": round(total_parameters / params, 8),
            "parameter_scale_only": True,
            "model_card": item["model_card"]
        })

    eval_report: dict[str, Any] = {"status": "not_run", "reason": "No independent held-out evaluation text supplied."}
    if evaluation_text is not None:
        eval_report = _evaluate_bytes(model, evaluation_text.read_text(encoding="utf-8"), config.block_size)

    return {
        "schema_version": 1,
        "audit": "AURORA_FOUNDATION_ARCHITECTURE_AUDIT_V1",
        "status": "passed_engineering_integrity_checks",
        "model": {
            "architecture": "decoder-only causal Transformer",
            "config": config.to_dict(),
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "checkpoint_loaded": checkpoint_loaded,
            "initialisation": "checkpoint" if checkpoint_loaded else "random_initialisation",
            "tokenizer": "UTF-8 byte tokenizer (256 token IDs)",
            "forward_pass_finite": finite_forward,
            "causal_attention": True
        },
        "published_reference_models": reference_rows,
        "reference_policy": references.get("evaluation_policy", {}),
        "held_out_evaluation": eval_report,
        "strength_assessment": {
            "verdict": "not_established_without_a_trained_checkpoint_and_independent_held_out_corpus",
            "why": [
                "Parameter count and architecture are not capability measurements.",
                "A random-initialised model passing a forward pass proves software integrity only.",
                "Pythia reference sizes are architecture-scale context, not direct score comparisons.",
                "A fair model comparison requires both models evaluated on the same permitted held-out examples with tokenizer-aware metrics."
            ]
        }
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--references", type=Path, default=Path("configs/foundation-reference-models.json"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--evaluation-text", type=Path)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    args = parser.parse_args()
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    if args.evaluation_text is not None and not args.evaluation_text.is_file():
        parser.error(f"Evaluation text does not exist: {args.evaluation_text}")
    config = ModelConfig(
        block_size=args.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    )
    report = audit(
        config=config,
        references_path=args.references,
        checkpoint=args.checkpoint,
        evaluation_text=args.evaluation_text,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "parameters": report["model"]["total_parameters"],
        "checkpoint_loaded": report["model"]["checkpoint_loaded"],
        "held_out_evaluation": report["held_out_evaluation"]["status"],
        "strength_verdict": report["strength_assessment"]["verdict"],
        "report": str(args.output)
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
