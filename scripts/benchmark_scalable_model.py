"""Measure synthetic throughput and peak CUDA memory for a scalable AURORA model.

Results describe the hardware/runtime only; synthetic tokens are not a quality benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from aurora.scalable_model import AuroraScalableTransformer, ScalableModelConfig


def run_benchmark(
    config: ScalableModelConfig,
    *,
    device_name: str = "auto",
    mode: str = "inference",
    batch_size: int = 1,
    sequence_length: int = 128,
    warmup_steps: int = 1,
    steps: int = 3,
    precision: str = "fp32",
) -> dict[str, Any]:
    if mode not in {"inference", "training"}:
        raise ValueError("mode must be inference or training.")
    if batch_size < 1 or sequence_length < 1 or sequence_length > config.block_size:
        raise ValueError("batch_size and sequence_length must be positive and fit the configured context.")
    if warmup_steps < 0 or steps < 1:
        raise ValueError("warmup_steps must be non-negative and steps must be positive.")
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    if precision not in {"fp32", "bf16"}:
        raise ValueError("precision must be fp32 or bf16.")
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support BF16.")
    if precision == "bf16" and device.type == "cpu" and not hasattr(torch, "autocast"):
        raise ValueError("CPU BF16 autocast is unavailable in this PyTorch build.")

    torch.manual_seed(42)
    model = AuroraScalableTransformer(config).to(device)
    tokens = torch.randint(0, config.vocab_size, (batch_size, sequence_length), device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4) if mode == "training" else None
    autocast_enabled = precision == "bf16"
    context = lambda: torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=autocast_enabled,
    )

    def step() -> None:
        if mode == "training":
            model.train()
            assert optimizer is not None
            optimizer.zero_grad(set_to_none=True)
            with context():
                _, loss = model(tokens, tokens)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("Synthetic training benchmark produced non-finite loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        else:
            model.eval()
            with torch.no_grad(), context():
                logits, _ = model(tokens)
            if not torch.isfinite(logits).all():
                raise RuntimeError("Synthetic inference benchmark produced non-finite logits.")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup_steps):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    start = time.perf_counter()
    for _ in range(steps):
        step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise RuntimeError("Benchmark timer returned an invalid elapsed time.")

    tokens_processed = batch_size * sequence_length * steps
    return {
        "schema_version": 1,
        "benchmark": "AURORA_SYNTHETIC_THROUGHPUT_V1",
        "status": "completed",
        "benchmark_type": "synthetic_runtime_measurement_not_capability_evaluation",
        "mode": mode,
        "device": str(device),
        "precision": precision,
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "warmup_steps": warmup_steps,
        "measured_steps": steps,
        "tokens_processed": tokens_processed,
        "elapsed_seconds": elapsed,
        "milliseconds_per_step": elapsed * 1000 / steps,
        "tokens_per_second": tokens_processed / elapsed,
        "parameters": model.parameter_count(),
        "fp32_weight_storage_bytes": model.parameter_count() * 4,
        "peak_cuda_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "synthetic_loss_or_quality_score": None,
        "note": "Random synthetic tokens measure execution speed and memory only; they do not measure learned capability."
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/model-70m.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--mode", choices=("inference", "training"), default="inference")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    try:
        report = run_benchmark(
            ScalableModelConfig.from_json(args.config),
            device_name=args.device,
            mode=args.mode,
            batch_size=args.batch_size,
            sequence_length=args.sequence_length,
            warmup_steps=args.warmup_steps,
            steps=args.steps,
            precision=args.precision,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "device": report["device"],
        "mode": report["mode"],
        "tokens_per_second": report["tokens_per_second"],
        "peak_cuda_memory_bytes": report["peak_cuda_memory_bytes"],
        "report": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
