import json
from pathlib import Path

import pytest

from aurora.dataset_curation import curate_registered_datasets
from aurora.dataset_quality import analyse_curated_manifest
from aurora.dataset_registry import register_dataset
from aurora.dataset_review import record_dataset_review
from aurora.dataset_mixture import build_training_mixture
from aurora.first_experiment import (
    FirstExperimentError,
    prepare_first_experiment,
    verify_reviewed_mixture,
    launch_first_experiment,
)


def _make_ready_workspace(tmp_path: Path):
    registry = tmp_path / "registry.jsonl"
    ledger = tmp_path / "reviews.jsonl"
    source_path = tmp_path / "source.txt"
    source_path.write_text(
        "\n\n".join(
            f"Original mathematics lesson {i} teaches number concepts and worked examples for careful study."
            for i in range(12)
        ),
        encoding="utf-8",
    )
    source = register_dataset(
        source_path, registry,
        source="Original author-provided learning material",
        license_name="CC0-1.0",
        permission_basis="Public-domain dedication checked against source record",
        intended_use="Foundation pretraining",
        split="train",
    )
    record_dataset_review(
        registry, ledger, dataset_sha256=source["sha256"],
        reviewer="human reviewer",
        review_basis="Checked original source terms and intended training use",
        decision="approved",
    )
    curated = tmp_path / "curated"
    curate_registered_datasets(registry, curated, splits=("train",))
    quality = tmp_path / "quality.json"
    analyse_curated_manifest(curated / "train.manifest.jsonl", quality)
    mixture_config = tmp_path / "mixture.json"
    mixture_config.write_text(json.dumps({
        "schema_version": 1,
        "seed": 7,
        "dataset_weights": {source["sha256"]: 1.0},
    }), encoding="utf-8")
    output_dir = tmp_path / "mixture"
    build_training_mixture(
        registry, curated / "train.manifest.jsonl", quality,
        ledger, mixture_config, output_dir,
    )
    training_config = tmp_path / "tiny.json"
    training_config.write_text(json.dumps({
        "vocab_size": 256,
        "block_size": 8,
        "d_model": 8,
        "n_heads": 2,
        "n_layers": 1,
        "dropout": 0.0,
        "seed": 7,
        "learning_rate": 0.001,
        "batch_size": 2,
        "steps": 2,
        "validation_fraction": 0.2,
        "eval_interval": 1,
        "eval_batches": 1,
    }), encoding="utf-8")
    test_data = tmp_path / "independent-test.txt"
    test_data.write_text(
        "Independent test material for measuring byte prediction on held-out text. " * 12,
        encoding="utf-8",
    )
    register_dataset(
        test_data, registry,
        source="Independent evaluation material",
        license_name="CC0-1.0",
        permission_basis="Public-domain dedication checked for evaluation use",
        intended_use="Independent final evaluation only",
        split="test",
    )
    return registry, ledger, output_dir / "mixture-report.json", training_config, test_data


def test_first_experiment_preflight_verifies_reviewed_sources_and_test_split(tmp_path: Path):
    registry, ledger, report, config, test_data = _make_ready_workspace(tmp_path)
    readiness = prepare_first_experiment(
        report, registry, ledger, config, test_data_path=test_data,
    )
    assert readiness["status"] == "ready_for_training_experiment"
    assert readiness["training_started"] is False
    assert readiness["verified_source_count"] == 1
    assert readiness["verified_document_count"] == 12
    assert readiness["independent_test_data_sha256"]
    assert readiness["preflight"]["status"] == "ready_for_training_experiment"


def test_first_experiment_blocks_changed_training_mixture(tmp_path: Path):
    registry, ledger, report, config, test_data = _make_ready_workspace(tmp_path)
    parsed = json.loads(report.read_text(encoding="utf-8"))
    Path(parsed["outputs"]["training_text"]).write_text("Changed after mixture report.", encoding="utf-8")
    with pytest.raises(FirstExperimentError, match="text hash"):
        verify_reviewed_mixture(report, registry, ledger)


def test_first_experiment_blocks_test_corpus_equal_to_training(tmp_path: Path):
    registry, ledger, report, config, _ = _make_ready_workspace(tmp_path)
    parsed = json.loads(report.read_text(encoding="utf-8"))
    same_data = Path(parsed["outputs"]["training_text"])
    with pytest.raises(FirstExperimentError, match="exactly matches"):
        prepare_first_experiment(report, registry, ledger, config, test_data_path=same_data)

def test_launch_rejects_training_artifact_changed_after_preflight(tmp_path: Path):
    registry, ledger, report, config, test_data = _make_ready_workspace(tmp_path)
    readiness = prepare_first_experiment(
        report, registry, ledger, config, test_data_path=test_data,
    )
    Path(readiness["training_data_path"]).write_text("Altered after preflight.", encoding="utf-8")
    with pytest.raises(FirstExperimentError, match="changed after preflight"):
        launch_first_experiment(
            readiness,
            config_path=config,
            test_data_path=test_data,
            checkpoint_path=tmp_path / "should-not-exist.pt",
            experiment_path=tmp_path / "should-not-exist.json",
        )
    assert not (tmp_path / "should-not-exist.pt").exists()



def test_first_experiment_requires_aaia_receipt_before_training(tmp_path: Path):
    registry, ledger, report, config, test_data = _make_ready_workspace(tmp_path)
    readiness = prepare_first_experiment(
        report, registry, ledger, config, test_data_path=test_data,
    )
    with pytest.raises(FirstExperimentError, match="AAIA learning-gate report is required"):
        launch_first_experiment(
            readiness,
            config_path=config,
            test_data_path=test_data,
            checkpoint_path=tmp_path / "blocked.pt",
            experiment_path=tmp_path / "blocked.json",
        )
    assert not (tmp_path / "blocked.pt").exists()
