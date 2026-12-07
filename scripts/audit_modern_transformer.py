"""Audit an AURORA modern Transformer config without training or changing weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from aurora.modern_transformer import AuroraModernTransformer, ModernTransformerConfig


def audit_modern_transformer(
    config_path: str | Path, *, device_name: str = "cpu",
    smoke_sequence_length: int = 2, seed: int = 42,
) -> dict[str, Any]:
    config = ModernTransformerConfig.from_json(config_path)
    if smoke_sequence_length < 1 or smoke_sequence_length > config.block_size:
        raise ValueError("smoke_sequence_length must be within the configured context length.")
    if device_name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    torch.manual_seed(seed)
    device = torch.device(device_name)
    model = AuroraModernTransformer(config).to(device).eval()
    actual = model.parameter_count()
    estimated = config.estimated_parameter_count()
    if actual != estimated:
        raise RuntimeError(f"Parameter estimate mismatch: config={estimated}, instantiated={actual}.")
    token_ids = torch.randint(0, config.vocab_size, (1, smoke_sequence_length), device=device)
    with torch.no_grad():
        logits, loss = model(token_ids, token_ids)
    if loss is None or not torch.isfinite(loss) or not torch.isfinite(logits).all():
        raise RuntimeError("Modern Transformer smoke forward produced non-finite outputs.")
    return {
        "schema_version": 1,
        "model_family": "experimental_dense_decoder_transformer",
        "config_path": str(config_path),
        "device": str(device),
        "parameter_count": actual,
        "estimated_parameter_count": estimated,
        "parameter_estimate_matches": actual == estimated,
        "within_parameter_budget": actual <= config.max_parameters,
        "logits_shape": list(logits.shape),
        "smoke_loss": float(loss.item()),
        "components": ["RMSNorm", "RoPE", "Grouped-Query Attention", "SwiGLU"],
        "training_started": False,
        "weights_updated": False,
        "pretrained": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model-modern-70m-research.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke-sequence-length", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = audit_modern_transformer(
        args.config, device_name=args.device,
        smoke_sequence_length=args.smoke_sequence_length, seed=args.seed,
    )
    rendered = json.dumps(report, indent=2)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
