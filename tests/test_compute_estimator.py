import pytest
from aurora.compute_estimator import estimate_dense_training

def test_dense_training_flops_match_six_nd_estimate():
    report = estimate_dense_training(parameters=70_000_000, tokens_per_parameter=20)
    assert report["training_tokens"] == 1_400_000_000
    assert report["estimated_training_flops"] == 588_000_000_000_000_000
    assert report["fp32_parameter_bytes"] == 280_000_000
    assert report["bf16_parameter_bytes"] == 140_000_000
    assert "No training run is launched by this estimator." in report["assumptions"]

def test_hardware_time_is_explicitly_idealized():
    report = estimate_dense_training(parameters=1_000_000, training_tokens=10_000_000,
        peak_hardware_tflops=100, utilization=0.25)
    assert report["hardware"]["effective_tflops"] == 25
    assert report["hardware"]["idealized_seconds"] > 0
    assert "Idealized" in report["hardware"]["warning"]

@pytest.mark.parametrize("kwargs", [
    {"parameters": 0, "training_tokens": 1},
    {"parameters": 10, "training_tokens": 0},
    {"parameters": 10},
    {"parameters": 10, "training_tokens": 1, "tokens_per_parameter": 1},
    {"parameters": 10, "training_tokens": 1, "utilization": 0},
])
def test_invalid_estimates_are_rejected(kwargs):
    with pytest.raises(ValueError):
        estimate_dense_training(**kwargs)
