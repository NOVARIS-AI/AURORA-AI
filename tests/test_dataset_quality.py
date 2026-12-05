import json
from pathlib import Path

import pytest

from aurora.dataset_quality import analyse_curated_manifest, analyse_document


def test_long_english_document_gets_conservative_language_candidate():
    text = (
        "The student and the teacher are learning about biology. "
        "This lesson explains how cells and organisms work with energy. "
        "The students have their notes and they study the lesson together. "
        "The teacher explains the concept and gives the class an assessment."
    )
    result = analyse_document(text)
    assert result["language"] == "en"
    assert result["language_status"] == "heuristic_candidate"
    assert any(item["label"] == "biology" for item in result["domain_candidates"])


def test_short_or_unrecognised_text_stays_unknown_and_is_not_approved():
    result = analyse_document("Bonjour monde.")
    assert result["language"] == "unknown"
    assert "very_short_document" in result["quality_flags"]


def test_repetition_is_flagged_without_deleting_document():
    result = analyse_document(" ".join(["science"] * 30))
    assert "low_lexical_diversity" in result["quality_flags"]
    assert result["quality_status"] == "needs_review"


def test_manifest_analysis_preserves_provenance_and_never_approves(tmp_path: Path):
    manifest = tmp_path / "train.manifest.jsonl"
    row = {
        "document_id": "document:abc",
        "source_id": "source:def",
        "split": "train",
        "content_sha256": "abc123",
        "text": "The student and teacher are learning. " * 8,
        "rights_review_status": "requires_human_review",
    }
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    output = tmp_path / "quality.json"
    report = analyse_curated_manifest(manifest, output)
    saved = json.loads(output.read_text(encoding="utf-8"))

    assert report["document_count"] == 1
    assert saved["documents"][0]["document_id"] == "document:abc"
    assert saved["documents"][0]["source_id"] == "source:def"
    assert saved["documents"][0]["rights_review_status"] == "requires_human_review"
    assert saved["documents"][0]["training_eligibility"] == "not_assessed"
    assert saved["training_eligibility_granted"] is False


def test_invalid_manifest_jsonl_is_rejected(tmp_path: Path):
    manifest = tmp_path / "bad.jsonl"
    manifest.write_text("{broken\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSONL"):
        analyse_curated_manifest(manifest, tmp_path / "out.json")
