import json
from pathlib import Path

from aurora.compute_estimator import estimate_dense_training
from aurora.tokenizer_research import benchmark_byte_tokenizer


def test_unified_foundation_research_contract_is_versioned():
    config = json.loads(Path("configs/foundation-model-research.json").read_text(encoding="utf-8"))
    assert config["research_target"] == "unified_multimodal_foundation_model"
    assert config["text_baseline"]["current_config"] == "configs/model-modern-70m-research.json"
    assert config["tokenizer_research"]["baseline"] == "byte-v1"
    assert config["tokenizer_research"]["migration_allowed"] is True
    assert config["promotion_policy"]["capability_claim_requires_independent_benchmark"] is True


def test_tokenizer_research_does_not_change_byte_baseline():
    report = benchmark_byte_tokenizer(["English", "Yorùbá", "العربية", "日本語", "🌍"])
    assert report["all_samples_round_trip_exactly"] is True
    assert report["bytes_per_token"] == 1.0


def test_scale_plan_compute_estimates_are_monotonic():
    sizes = [70_405_120, 350_000_000, 1_000_000_000, 3_000_000_000]
    estimates = [
        estimate_dense_training(parameters=size, tokens_per_parameter=20)["estimated_training_flops"]
        for size in sizes
    ]
    assert estimates == sorted(estimates)
