import hashlib
import json

import pytest

from aurora.dataset_registry import register_dataset
from aurora.knowledge_river import KnowledgeRiverError, process_knowledge_river
from aurora.learning_gate import build_learning_gate_report



def _gate_report(tmp_path, *paths):
    candidates = []
    for index, path in enumerate(paths):
        raw = path.read_bytes()
        candidates.append({
            "candidate_id": f"knowledge-{index}",
            "kind": "knowledge_candidate",
            "evidence": {
                "source_and_version": f"test fixture {index}",
                "content_sha256": hashlib.sha256(raw).hexdigest(),
                "provenance": "original synthetic test fixture",
                "permission_basis": "created for automated tests",
                "privacy_review": "passed",
                "safety_review": "passed",
                "quality_review": "passed",
                "human_review": "approved",
                "evaluation_plan": "test-only knowledge processing checks",
            },
        })
    report_path = tmp_path / "knowledge-aaia-gate.json"
    report_path.write_text(json.dumps(build_learning_gate_report(candidates)), encoding="utf-8")
    return report_path


def _register(path, manifest, *, split="knowledge"):
    return register_dataset(
        path, manifest,
        source="Test publisher",
        license_name="CC0-1.0",
        permission_basis="Documented permission for local research processing",
        intended_use="Knowledge organisation experiment",
        split=split,
    )


def test_processes_registered_knowledge_with_source_trace_and_unverified_claims(tmp_path):
    corpus = tmp_path / "science.txt"
    corpus.write_text(
        "Water is a chemical substance made of hydrogen and oxygen.\n"
        "It is essential for many biological processes.\n\n"
        "Cells are the basic structural units of living organisms.\n",
        encoding="utf-8",
    )
    manifest = tmp_path / "manifest.jsonl"
    output = tmp_path / "river.json"
    _register(corpus, manifest)

    gate = _gate_report(tmp_path, corpus)
    bundle = process_knowledge_river(manifest, output, aaia_gate_report_path=gate)

    assert bundle["summary"]["source_count"] == 1
    assert bundle["summary"]["unique_segment_count"] == 2
    assert bundle["summary"]["candidate_claim_count"] >= 2
    assert bundle["summary"]["all_claims_unverified"] is True
    assert all(claim["evidence_status"] == "unverified" for claim in bundle["candidate_claims"])
    assert all("source_id" in segment and "source_line_start" in segment for segment in bundle["segments"])
    assert json.loads(output.read_text(encoding="utf-8"))["schema_version"] == 1


def test_exact_duplicate_paragraphs_are_linked_not_lost_without_trace(tmp_path):
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("A paragraph with enough words to remain a segment.\n", encoding="utf-8")
    second.write_text("A paragraph with enough words to remain a segment.\n\nA separate unique paragraph makes this a distinct dataset file.\n", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    _register(first, manifest)
    _register(second, manifest)

    gate = _gate_report(tmp_path, first, second)
    bundle = process_knowledge_river(manifest, tmp_path / "river.json", aaia_gate_report_path=gate)

    assert bundle["summary"]["unique_segment_count"] == 2
    assert bundle["summary"]["exact_duplicate_segment_count"] == 1
    assert bundle["duplicate_links"][0]["duplicate_of_segment_id"] == bundle["segments"][0]["segment_id"]


def test_refuses_changed_source_after_registration(tmp_path):
    corpus = tmp_path / "source.txt"
    corpus.write_text("Original registered text.\n", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    _register(corpus, manifest)
    corpus.write_text("Changed after registration.\n", encoding="utf-8")

    with pytest.raises(KnowledgeRiverError, match="changed since registration"):
        process_knowledge_river(manifest, tmp_path / "river.json", aaia_gate_report_path=_gate_report(tmp_path, corpus))


def test_defaults_to_knowledge_split_and_rejects_missing_selected_split(tmp_path):
    corpus = tmp_path / "train.txt"
    corpus.write_text("Training corpus has enough words for processing.\n", encoding="utf-8")
    manifest = tmp_path / "manifest.jsonl"
    _register(corpus, manifest, split="train")

    with pytest.raises(KnowledgeRiverError, match="No registered datasets"):
        process_knowledge_river(manifest, tmp_path / "river.json")


def test_rejects_invalid_split_selection(tmp_path):
    with pytest.raises(KnowledgeRiverError, match="non-empty subset"):
        process_knowledge_river(tmp_path / "missing.jsonl", tmp_path / "river.json", aaia_gate_report_path=tmp_path / "missing-gate.json", splits=("unknown",))
