import json
from pathlib import Path

import pytest

from aurora.dataset_curation import curate_registered_datasets
from aurora.dataset_mixture import DatasetMixtureError, build_training_mixture
from aurora.dataset_quality import analyse_curated_manifest
from aurora.dataset_registry import register_dataset
from aurora.dataset_review import record_dataset_review


def _corpus(label: str) -> str:
    return "\n\n".join(
        f"The {label} lesson number {index} explains how students study concepts and practise examples carefully."
        for index in range(1, 5)
    ) + "\n"


def _prepared(tmp_path: Path):
    registry = tmp_path / "registry.jsonl"
    review_ledger = tmp_path / "reviews.jsonl"
    sources = []
    for label in ("mathematics", "biology"):
        path = tmp_path / f"{label}.txt"
        path.write_text(_corpus(label), encoding="utf-8")
        row = register_dataset(
            path, registry, source=f"Original {label} source",
            license_name="CC0-1.0", permission_basis="Public domain declaration verified",
            intended_use="Foundation pretraining", split="train",
        )
        sources.append(row)
    curated_dir = tmp_path / "curated"
    curate_registered_datasets(registry, curated_dir, splits=("train",))
    quality_path = tmp_path / "quality.json"
    analyse_curated_manifest(curated_dir / "train.manifest.jsonl", quality_path)
    return registry, review_ledger, sources, curated_dir / "train.manifest.jsonl", quality_path


def test_pending_sources_block_mixture(tmp_path: Path):
    registry, ledger, sources, manifest, quality = _prepared(tmp_path)
    config = tmp_path / "mixture.json"
    config.write_text(json.dumps({
        "schema_version": 1,
        "dataset_weights": {sources[0]["sha256"]: 1.0},
    }), encoding="utf-8")
    with pytest.raises(DatasetMixtureError, match="not approved"):
        build_training_mixture(registry, manifest, quality, ledger, config, tmp_path / "out")


def test_review_ledger_latest_decision_is_source_hash_bound(tmp_path: Path):
    registry, ledger, sources, _, _ = _prepared(tmp_path)
    digest = sources[0]["sha256"]
    record_dataset_review(
        registry, ledger, dataset_sha256=digest, reviewer="reviewer",
        review_basis="Checked source licence and permitted use", decision="approved",
    )
    record_dataset_review(
        registry, ledger, dataset_sha256=digest, reviewer="reviewer",
        review_basis="New review found permission unclear", decision="rejected",
    )
    config = tmp_path / "mixture.json"
    config.write_text(json.dumps({
        "schema_version": 1,
        "dataset_weights": {digest: 1.0},
    }), encoding="utf-8")
    with pytest.raises(DatasetMixtureError, match="not approved"):
        build_training_mixture(registry, tmp_path / "curated/train.manifest.jsonl",
                               tmp_path / "quality.json", ledger, config, tmp_path / "out")


def test_weighted_mixture_is_deterministic_and_train_only(tmp_path: Path):
    registry, ledger, sources, manifest, quality = _prepared(tmp_path)
    for source in sources:
        record_dataset_review(
            registry, ledger, dataset_sha256=source["sha256"], reviewer="reviewer",
            review_basis="Checked exact source terms and intended-use permission",
            decision="approved",
        )
    config = tmp_path / "mixture.json"
    config.write_text(json.dumps({
        "schema_version": 1,
        "seed": 9,
        "target_documents": 4,
        "dataset_weights": {
            sources[0]["sha256"]: 3.0,
            sources[1]["sha256"]: 1.0,
        },
    }), encoding="utf-8")
    first = build_training_mixture(registry, manifest, quality, ledger, config, tmp_path / "out1")
    second = build_training_mixture(registry, manifest, quality, ledger, config, tmp_path / "out2")
    assert first["status"] == "prepared_not_trained"
    assert first["selected_document_count"] == 4
    assert first["safeguards"]["split_used"] == "train_only"
    assert first["safeguards"]["validation_or_test_consumed"] is False
    assert first["safeguards"]["model_training_started"] is False
    source_counts = {row["dataset_sha256"]: row["selected_documents"] for row in first["sources"]}
    assert source_counts[sources[0]["sha256"]] == 3
    assert source_counts[sources[1]["sha256"]] == 1
    text1 = (tmp_path / "out1/train-mixture.txt").read_text(encoding="utf-8")
    text2 = (tmp_path / "out2/train-mixture.txt").read_text(encoding="utf-8")
    assert text1 == text2
    rows = [
        json.loads(line)
        for line in (tmp_path / "out1/train-mixture.manifest.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 4
    assert all(row["split"] == "train" for row in rows)
    assert all(row["training_eligibility"] == "human_source_review_attested_quality_not_certified" for row in rows)


def test_mixture_rejects_validation_source(tmp_path: Path):
    registry = tmp_path / "registry.jsonl"
    path = tmp_path / "validation.txt"
    path.write_text(_corpus("history"), encoding="utf-8")
    row = register_dataset(
        path, registry, source="Original source", license_name="CC0-1.0",
        permission_basis="Public domain declaration verified",
        intended_use="Evaluation", split="validation",
    )
    ledger = tmp_path / "reviews.jsonl"
    record_dataset_review(
        registry, ledger, dataset_sha256=row["sha256"], reviewer="reviewer",
        review_basis="Checked evaluation permission", decision="approved",
    )
    config = tmp_path / "mixture.json"
    config.write_text(json.dumps({
        "schema_version": 1,
        "dataset_weights": {row["sha256"]: 1.0},
    }), encoding="utf-8")
    with pytest.raises(DatasetMixtureError, match="not assigned to the train split"):
        build_training_mixture(registry, tmp_path / "missing.jsonl", tmp_path / "quality.json",
                               ledger, config, tmp_path / "out")

def test_source_change_after_review_blocks_mixture(tmp_path: Path):
    registry, ledger, sources, manifest, quality = _prepared(tmp_path)
    source_hash = sources[0]["sha256"]
    record_dataset_review(
        registry, ledger, dataset_sha256=source_hash, reviewer="reviewer",
        review_basis="Checked exact source terms", decision="approved",
    )
    Path(sources[0]["dataset_path"]).write_text("Changed after review.\\n", encoding="utf-8")
    config = tmp_path / "mixture.json"
    config.write_text(json.dumps({
        "schema_version": 1,
        "dataset_weights": {source_hash: 1.0},
    }), encoding="utf-8")
    with pytest.raises(DatasetMixtureError, match="changed after review"):
        build_training_mixture(registry, manifest, quality, ledger, config, tmp_path / "out")
