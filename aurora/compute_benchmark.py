"""Synthetic forward/backward benchmark for AURORA candidate compute planning.

This validates model execution and gradient finiteness without an optimizer step,
dataset access, checkpoint, or parameter update. It is not a training run.
"""
from __future__ import annotations

import time
from typing import Any

import torch

from aurora.modern_transformer import AuroraModernTransformer, ModernTransformerConfig


def benchmark_candidate(
    config: ModernTransformerConfig,
    *,
    device_name: str = "auto",
    batch_size: int = 1,
    sequence_length: int = 512,
    warmup_steps: int = 1,
    measured_steps: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    if batch_size < 1 or sequence_length < 2:
        raise ValueError("batch_size must be positive and sequence_length at least 2.")
    if sequence_length > config.block_size:
        raise ValueError("sequence_length cannot exceed configured block_size.")
    if warmup_steps < 0 or measured_steps < 1:
        raise ValueError("warmup_steps must be non-negative and measured_steps positive.")

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)

    model = AuroraModernTransformer(config).to(device)
    model.train()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)

    def one_step() -> float:
        inputs = torch.randint(config.vocab_size, (batch_size, sequence_length), generator=generator)
        targets = torch.randint(config.vocab_size, (batch_size, sequence_length), generator=generator)
        inputs, targets = inputs.to(device), targets.to(device)
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype,
                            enabled=use_bf16 or use_fp16):
            _, loss = model(inputs, targets)
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError("Synthetic benchmark produced a missing or non-finite loss.")
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or any(not torch.isfinite(grad).all() for grad in gradients):
            raise RuntimeError("Synthetic benchmark produced missing or non-finite gradients.")
        return float(loss.detach().float().item())

    for _ in range(warmup_steps):
        one_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    losses = [one_step() for _ in range(measured_steps)]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    model.zero_grad(set_to_none=True)

    result: dict[str, Any] = {
        "schema_version": 1,
        "benchmark": "synthetic_forward_backward_no_optimizer_step",
        "status": "passed",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "batch_size": batch_size,
        "sequence_length": sequence_length,
        "warmup_steps": warmup_steps,
        "measured_steps": measured_steps,
        "parameter_count": model.parameter_count(),
        "precision": "bf16_autocast" if use_bf16 else "fp16_autocast" if use_fp16 else "fp32",
        "mean_loss": sum(losses) / len(losses),
        "seconds": elapsed,
        "steps_per_second": measured_steps / elapsed if elapsed else None,
        "tokens_per_second": measured_steps * batch_size * sequence_length / elapsed if elapsed else None,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "optimizer_steps": 0,
        "training_started": False,
        "weights_updated": False,
        "synthetic_data_only": True,
        "note": "Execution/gradient smoke benchmark only. It does not validate data rights, full training throughput, convergence, or full-run memory needs.",
    }
    return result
