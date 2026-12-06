import json

import pytest

from aurora.resource_registry import (
    ResourceRegistryError,
    build_resource_registry,
    validate_resource_catalog,
)


def _catalog():
    return {
        "schema_version": 1,
        "title": "test catalogue",
        "datasets_and_archives": [
            {"id": "sample_data", "name": "Sample data", "url": "https://example.org/data",
             "modalities": ["text"], "licence_note": "Check terms."},
        ],
        "frameworks_and_reference_implementations": [
            {"id": "sample_framework", "name": "Framework", "url": "https://example.org/framework"},
        ],
        "compute_options": [
            {"id": "paid_gpu", "name": "Paid GPU", "url": "https://example.org/gpu", "cost_class": "paid"},
        ],
        "training_references": [
            {"id": "paper_ref", "name": "Paper", "url": "https://example.org/paper"},
        ],
    }


def test_registry_classifies_resources_without_approving_training(tmp_path):
    catalog_path = tmp_path / "catalog.json"
    output_path = tmp_path / "registry.json"
    catalog_path.write_text(json.dumps(_catalog()), encoding="utf-8")
    report = build_resource_registry(catalog_path, output_path)
    saved = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["resource_count"] == 4
    assert saved["policy"]["no_dataset_downloaded"] is True
    assert saved["policy"]["no_training_approval_granted"] is True
    assert saved["policy"]["training_started"] is False
    statuses = {item["id"]: item["status"] for item in saved["resources"]}
    assert statuses == {
        "sample_data": "review_required",
        "sample_framework": "reference_only",
        "paid_gpu": "approval_required",
        "paper_ref": "reference_only",
    }
    assert all(item["training_approved"] is False for item in saved["resources"])


def test_catalogue_rejects_duplicate_ids_and_non_https_urls():
    catalog = _catalog()
    catalog["training_references"][0]["id"] = "sample_data"
    with pytest.raises(ResourceRegistryError, match="duplicate"):
        validate_resource_catalog(catalog)
    catalog = _catalog()
    catalog["datasets_and_archives"][0]["url"] = "http://example.org/data"
    with pytest.raises(ResourceRegistryError, match="HTTPS"):
        validate_resource_catalog(catalog)


def test_catalogue_rejects_embedded_url_credentials():
    catalog = _catalog()
    catalog["datasets_and_archives"][0]["url"] = "https://user:pass@example.org/data"
    with pytest.raises(ResourceRegistryError, match="HTTPS"):
        validate_resource_catalog(catalog)


def test_catalogue_requires_every_resource_collection():
    catalog = _catalog()
    del catalog["compute_options"]
    with pytest.raises(ResourceRegistryError, match="compute_options"):
        validate_resource_catalog(catalog)
