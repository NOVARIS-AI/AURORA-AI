from scripts.benchmark_scalable_model import run_benchmark
from aurora.scalable_model import ScalableModelConfig


def test_synthetic_benchmark_reports_runtime_without_claiming_capability():
    config = ScalableModelConfig(
        block_size=8, d_model=16, n_heads=2, n_layers=1,
        dropout=0.0, target_parameters=1, max_parameters=100_000,
        gradient_checkpointing=False,
    )
    report = run_benchmark(
        config, device_name="cpu", mode="inference",
        batch_size=1, sequence_length=4, warmup_steps=0, steps=1,
    )
    assert report["status"] == "completed"
    assert report["tokens_processed"] == 4
    assert report["tokens_per_second"] > 0
    assert report["benchmark_type"] == "synthetic_runtime_measurement_not_capability_evaluation"
    assert report["synthetic_loss_or_quality_score"] is None


def test_training_benchmark_runs_one_optimizer_step():
    config = ScalableModelConfig(
        block_size=8, d_model=16, n_heads=2, n_layers=1,
        dropout=0.0, target_parameters=1, max_parameters=100_000,
        gradient_checkpointing=True,
    )
    report = run_benchmark(
        config, device_name="cpu", mode="training",
        batch_size=1, sequence_length=4, warmup_steps=0, steps=1,
    )
    assert report["status"] == "completed"
    assert report["mode"] == "training"
    assert report["tokens_per_second"] > 0
