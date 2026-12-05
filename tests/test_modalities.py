import pytest

from aurora.modalities import (
    MODALITIES,
    ModalityManifestError,
    modality_catalog,
    require_aaia_approval,
    validate_modality_record,
    validate_multimodal_manifest,
)


def image_record(sample_id="img-1"):
    return {
        "sample_id": sample_id,
        "modality": "images",
        "source_id": "licensed-source-v1",
        "artifact_ref": "staging/images/example.png",
        "media_type": "image/png",
        "content_sha256": "a" * 64,
        "metadata": {"width": 640, "height": 480},
    }


def test_catalog_covers_broad_model_modalities_and_marks_only_text_as_baseline():
    catalog = modality_catalog()
    assert {"text", "code", "mathematics", "images", "audio", "speech", "music",
            "video", "3d_geometry", "spatial_motion", "robotics_actions",
            "sensor_timeseries", "geospatial", "scientific_data",
            "biological_sequences", "graphs_knowledge", "tool_traces"} <= set(catalog)
    assert catalog["text"]["status"] == "baseline"
    assert all(spec["status"] == "research_scaffold" for key, spec in catalog.items() if key != "text")


def test_valid_image_record_passes_structural_validation():
    assert validate_modality_record(image_record()) == []


def test_missing_audio_metadata_is_rejected():
    record = {
        "sample_id": "audio-1", "modality": "audio", "source_id": "source",
        "artifact_ref": "staging/audio.wav", "media_type": "audio/wav",
        "content_sha256": "b" * 64, "metadata": {"channels": 1},
    }
    errors = validate_modality_record(record)
    assert any("sample_rate_hz" in error for error in errors)
    assert any("duration_seconds" in error for error in errors)


def test_unknown_modality_is_rejected():
    with pytest.raises(ModalityManifestError, match="Unknown modality"):
        validate_modality_record({"modality": "telepathy"})


def test_manifest_reports_duplicates_and_never_claims_learning_approval():
    report = validate_multimodal_manifest([image_record(), image_record()])
    assert report["valid_count"] == 1
    assert report["invalid_count"] == 1
    assert report["learning_approved"] is False
    assert report["training_started"] is False


def test_aaia_approval_is_required_for_exact_sample_hash(tmp_path):
    record = image_record()
    with pytest.raises(ModalityManifestError, match="AAIA"):
        require_aaia_approval(record, str(tmp_path / "missing.json"))


def test_modality_catalog_is_copy_safe():
    catalog = modality_catalog()
    catalog["images"]["media_types"].append("text/plain")
    assert "text/plain" not in MODALITIES["images"]["media_types"]
