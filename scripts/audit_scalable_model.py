"""Instantiate and audit the configurable AURORA scalable text backbone."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from aurora.scalable_model import AuroraScalableTransformer, ScalableModelConfig


def audit(config_path: Path) -> dict:
    config = ScalableModelConfig.from_json(config_path)
    torch.manual_seed(2026)
    model = AuroraScalableTransformer(config)
    model.eval()
    probe = torch.tensor([[65, 85, 82, 79, 82, 65]], dtype=torch.long)
    with torch.no_grad():
        logits, loss = model(probe, torch.tensor([[85, 82, 79, 82, 65, 33]], dtype=torch.long))
    finite = bool(torch.isfinite(logits).all().item() and loss is not None and torch.isfinite(loss).item())
    if not finite:
        raise RuntimeError("Scalable model forward-pass integrity check failed.")
    count = model.parameter_count()
    trainable = model.parameter_count(trainable_only=True)
    return {
        "schema_version": 1,
        "audit": "AURORA_SCALABLE_MODEL_AUDIT_V1",
        "status": "passed_engineering_integrity_checks",
        "model": {
            "config": config.to_dict(),
            "total_parameters": count,
            "trainable_parameters": trainable,
            "target_parameters": config.target_parameters,
            "maximum_parameters": config.max_parameters,
            "within_parameter_budget": count <= config.max_parameters,
            "target_deviation_fraction": abs(count - config.target_parameters) / config.target_parameters,
            "weight_tying": model.output.weight is model.token_embedding.weight,
            "forward_pass_finite": finite,
            "probe_loss": float(loss.item()),
            "initialization": "random_initialization",
            "pretrained": False
        },
        "capability_verdict": "not_measured; requires permitted training data and independent held-out benchmarks",
        "note": "Synthetic probe checks software integrity only. It is not a language capability or quality benchmark."
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/model-70m.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "parameters": report["model"]["total_parameters"],
        "trainable_parameters": report["model"]["trainable_parameters"],
        "weight_tying": report["model"]["weight_tying"],
        "pretrained": report["model"]["pretrained"],
        "report": str(args.output)
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
