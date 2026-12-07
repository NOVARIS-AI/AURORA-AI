"""First-order compute estimates for dense decoder training."""
from __future__ import annotations
from typing import Any

def estimate_dense_training(*, parameters: int, training_tokens: int | None = None,
                            tokens_per_parameter: float | None = None,
                            peak_hardware_tflops: float | None = None,
                            utilization: float = 0.30) -> dict[str, Any]:
    """Estimate dense training FLOPs using C ~= 6*N*D; does not launch training."""
    if isinstance(parameters, bool) or not isinstance(parameters, int) or parameters < 1:
        raise ValueError("parameters must be a positive integer.")
    if (training_tokens is None) == (tokens_per_parameter is None):
        raise ValueError("Provide exactly one of training_tokens or tokens_per_parameter.")
    if training_tokens is None:
        if tokens_per_parameter is None or tokens_per_parameter <= 0:
            raise ValueError("tokens_per_parameter must be positive.")
        training_tokens = int(parameters * tokens_per_parameter)
    if isinstance(training_tokens, bool) or not isinstance(training_tokens, int) or training_tokens < 1:
        raise ValueError("training_tokens must be a positive integer.")
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1].")
    if peak_hardware_tflops is not None and peak_hardware_tflops <= 0:
        raise ValueError("peak_hardware_tflops must be positive.")
    flops = 6 * parameters * training_tokens
    result: dict[str, Any] = {
        "schema_version": 1, "estimator": "dense_decoder_6ND_first_order",
        "parameters": parameters, "training_tokens": training_tokens,
        "tokens_per_parameter": training_tokens / parameters,
        "estimated_training_flops": flops,
        "estimated_training_flops_scientific": f"{flops:.6e}",
        "fp32_parameter_bytes": parameters * 4,
        "bf16_parameter_bytes": parameters * 2,
        "rough_adamw_training_state_bytes_fp32": parameters * 16,
        "assumptions": [
            "Dense-model approximation C ~= 6*N*D.",
            "AdamW 16 bytes/parameter is a rough parameter+gradient+two-moment estimate.",
            "Activation, attention, temporary buffers, allocator fragmentation and runtime overhead are excluded.",
            "Not an MoE, multimodal, recurrent or measured hardware estimate.",
            "No training run is launched by this estimator."
        ]
    }
    if peak_hardware_tflops is not None:
        effective = peak_hardware_tflops * 1e12 * utilization
        seconds = flops / effective
        result["hardware"] = {
            "peak_tflops": peak_hardware_tflops, "assumed_utilization": utilization,
            "effective_tflops": peak_hardware_tflops * utilization,
            "idealized_seconds": seconds, "idealized_hours": seconds / 3600,
            "warning": "Idealized estimate only; actual throughput must be benchmarked."
        }
    return result
