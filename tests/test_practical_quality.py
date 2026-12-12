from __future__ import annotations

import json
from pathlib import Path

import pytest

from aurora.practical_quality import audit_practical_quality


def write_split(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def conversation(prompt: str, answer: str, source: str = "source-a") -> dict:
    return {
        "messages": [
            {"role": "system", "content": "Be accurate and clear."},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        "metadata": {"source_id": source},
    }


def make_corpus(root: Path) -> None:
    root.mkdir()
    write_split(root / "train.jsonl", [
        conversation("Explain how photosynthesis works in plants", "Photosynthesis is the process plants use to convert light energy into chemical energy.", "source-a"),
        conversation("Explain how photosynthesis works in plants", "Photosynthesis is the process plants use to convert light energy into chemical energy.", "source-b"),
        conversation("What is two plus two", "TODO"),
    ])
    write_split(root / "validation.jsonl", [
        conversation("Describe the water cycle in simple terms", "The water cycle describes how water moves between land, oceans and atmosphere.")
    ])
    write_split(root / "test.jsonl", [
        conversation("Why do objects fall toward Earth", "Objects fall because Earth's gravity attracts masses toward one another.")
    ])


def test_quality_audit_reports_duplicates_short_and_placeholder_answers_without_approval(tmp_path: Path):
    data = tmp_path / "data"
    make_corpus(data)
    report = audit_practical_quality(data)
    train = report["split_reports"]["train.jsonl"]
    assert train["exact_duplicate_prompt_groups"] == 1
    assert train["exact_duplicate_answer_groups"] == 1
    assert "very_short_user_prompt" in report["issue_counts"]
    assert "placeholder_like_answer" in report["issue_counts"]
    assert report["training_eligibility_granted"] is False
    assert report["training_authorized"] is False
    assert report["data_modified"] is False


def test_cross_split_prompt_duplicates_are_reported_without_raw_prompt(tmp_path: Path):
    data = tmp_path / "data"
    make_corpus(data)
    write_split(data / "validation.jsonl", [
        conversation("Explain how photosynthesis works in plants", "A sufficiently long explanation of the process follows.")
    ])
    report = audit_practical_quality(data)
    assert report["cross_split_exact_prompt_duplicates"]
    assert "Explain how photosynthesis works in plants" not in json.dumps(report)


def test_missing_split_and_invalid_jsonl_are_blocked(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    write_split(data / "train.jsonl", [])
    write_split(data / "validation.jsonl", [])
    with pytest.raises(ValueError, match="Missing required split"):
        audit_practical_quality(data)
    write_split(data / "test.jsonl", [])
    (data / "train.jsonl").write_text("{broken\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        audit_practical_quality(data)


def test_near_duplicate_scan_limit_is_explicitly_reported(tmp_path: Path):
    data = tmp_path / "data"
    make_corpus(data)
    report = audit_practical_quality(data, near_duplicate_limit=1)
    assert any("scan skipped" in warning for warning in report["warnings"])
