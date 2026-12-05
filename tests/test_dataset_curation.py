import hashlib
import json
from pathlib import Path

import pytest

from aurora.dataset_curation import (
    DatasetCurationError,
    curate_registered_datasets,
)


def _register(path: Path, registry: Path, split: str) -> None:
    raw = path.read_bytes()
    record = {
        "manifest_version": 1,
        "dataset_name": path.name,
        "dataset_path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "split": split,
        "provenance": {
            "source": "original test material",
            "license": "CC0-1.0",
            "permission_basis": "authored for testing",
        },
        "rights_review_status": "requires_human_review",
        "status": "registered_pending_human_rights_review",
    }
    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def test_curation_normalises_and_deduplicates_with_provenance(tmp_path: Path):
    source = tmp_path / "train.txt"
    source.write_text(
        "  First   document.\ncontinues here.\n\n"
        "Second document remains separate.\n\n"
        "First document. continues here.\n",
        encoding="utf-8",
    )
    registry = tmp_path / "manifest.jsonl"
    _register(source, registry, "train")

    report = curate_registered_datasets(
        registry, tmp_path / "curated", splits=("train",)
    )

    assert report["summary"]["unique_document_count"] == 2
    assert report["summary"]["exact_duplicate_document_count"] == 1
    assert report["summary"]["training_eligibility_granted"] is False

    output = (tmp_path / "curated" / "train.txt").read_text(encoding="utf-8")
    assert output == (
        "First document. continues here.\n\n"
        "Second document remains separate.\n"
    )
    rows = [
        json.loads(line)
        for line in (tmp_path / "curated" / "train.manifest.jsonl")
        .read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 2
    assert rows[0]["source_id"].startswith("source:")
    assert rows[0]["source_line_start"] == 1
    assert rows[0]["rights_review_status"] == "requires_human_review"
    assert rows[0]["training_eligibility"] == "not_assessed"


def test_exact_document_overlap_between_splits_is_blocked(tmp_path: Path):
    train = tmp_path / "train.txt"
    validation = tmp_path / "validation.txt"
    train.write_text("A shared document with enough words.\n", encoding="utf-8")
    validation.write_text("A shared document with enough words.\n", encoding="utf-8")
    registry = tmp_path / "manifest.jsonl"
    _register(train, registry, "train")
    _register(validation, registry, "validation")

    with pytest.raises(DatasetCurationError, match="leakage"):
        curate_registered_datasets(
            registry, tmp_path / "curated", splits=("train", "validation")
        )


def test_registered_source_hash_change_is_blocked(tmp_path: Path):
    source = tmp_path / "train.txt"
    source.write_text("Original registered source.\n", encoding="utf-8")
    registry = tmp_path / "manifest.jsonl"
    _register(source, registry, "train")
    source.write_text("Changed after registration.\n", encoding="utf-8")

    with pytest.raises(DatasetCurationError, match="changed since registration"):
        curate_registered_datasets(
            registry, tmp_path / "curated", splits=("train",)
        )


def test_invalid_split_and_empty_selection_are_blocked(tmp_path: Path):
    with pytest.raises(DatasetCurationError, match="subset"):
        curate_registered_datasets(
            tmp_path / "missing.jsonl", tmp_path / "out", splits=("knowledge",)
        )
    with pytest.raises(DatasetCurationError, match="No registered datasets"):
        curate_registered_datasets(
            tmp_path / "missing.jsonl", tmp_path / "out", splits=("train",)
        )


def test_empty_registered_text_produces_empty_split_artifacts(tmp_path: Path):
    source = tmp_path / "empty.txt"
    source.write_text("  \n\n", encoding="utf-8")
    registry = tmp_path / "manifest.jsonl"
    _register(source, registry, "train")

    report = curate_registered_datasets(
        registry, tmp_path / "curated", splits=("train",)
    )
    assert report["summary"]["unique_document_count"] == 0
    assert (tmp_path / "curated" / "train.txt").read_text(encoding="utf-8") == ""
