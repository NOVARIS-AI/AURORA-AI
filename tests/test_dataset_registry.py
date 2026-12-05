import json

import pytest

from aurora.dataset_registry import (
    DatasetRegistryError,
    list_registered_datasets,
    register_dataset,
)


def _register(path, registry, *, split="train", source="Example source"):
    return register_dataset(
        path,
        registry,
        source=source,
        license_name="CC0-1.0",
        permission_basis="Documented permission for this intended use",
        intended_use="Foundation-model research",
        split=split,
    )


def test_registers_audited_manifest_record(tmp_path):
    data = tmp_path / "corpus.txt"
    data.write_text("alpha\nbeta\n", encoding="utf-8")
    manifest = tmp_path / "data" / "manifest.jsonl"

    record = _register(data, manifest)

    assert record["manifest_version"] == 1
    assert record["split"] == "train"
    assert record["sha256"]
    assert record["status"] == "registered_pending_human_rights_review"
    assert record["provenance"]["fields_complete"] is True
    rows = list_registered_datasets(manifest)
    assert rows == [record]
    assert json.loads(manifest.read_text(encoding="utf-8").splitlines()[0]) == record


def test_rejects_same_content_across_different_splits(tmp_path):
    first = tmp_path / "train.txt"
    second = tmp_path / "validation.txt"
    first.write_text("same content\n", encoding="utf-8")
    second.write_text("same content\n", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"

    _register(first, manifest, split="train")
    with pytest.raises(DatasetRegistryError, match="already registered"):
        _register(second, manifest, split="validation")


def test_rejects_incomplete_provenance(tmp_path):
    data = tmp_path / "corpus.txt"
    data.write_text("some text\n", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"

    with pytest.raises(DatasetRegistryError, match="required before registration"):
        register_dataset(
            data,
            manifest,
            source="Example source",
            license_name="",
            permission_basis="",
            intended_use="Research",
            split="train",
        )
    assert not manifest.exists()


def test_rejects_invalid_split_and_empty_intended_use(tmp_path):
    data = tmp_path / "corpus.txt"
    data.write_text("some text\n", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"

    with pytest.raises(DatasetRegistryError, match="Invalid split"):
        _register(data, manifest, split="maybe")
    with pytest.raises(DatasetRegistryError, match="Intended use"):
        register_dataset(
            data, manifest, source="S", license_name="L",
            permission_basis="P", intended_use=" ", split="train"
        )
    assert not manifest.exists()


def test_refuses_to_append_to_corrupt_manifest(tmp_path):
    data = tmp_path / "corpus.txt"
    data.write_text("some text\n", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("{broken json}\n", encoding="utf-8")

    with pytest.raises(DatasetRegistryError, match="invalid JSON"):
        _register(data, manifest)
    assert manifest.read_text(encoding="utf-8") == "{broken json}\n"
