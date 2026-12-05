import json

import pytest

from aurora.dataset_audit import audit_text_corpus


def test_audit_records_hash_counts_and_exact_duplicate_lines(tmp_path):
    corpus = tmp_path / "sample.txt"
    corpus.write_text("alpha\n beta \nalpha\n\n", encoding="utf-8")

    report = audit_text_corpus(
        corpus,
        source="Public sample corpus",
        license_name="CC0-1.0",
        permission_basis="Verified public-domain dedication",
    )

    assert report["sha256"]
    assert report["bytes"] == corpus.stat().st_size
    assert report["nonempty_line_count"] == 3
    assert report["unique_nonempty_line_count"] == 2
    assert report["duplicate_nonempty_line_count"] == 1
    assert report["provenance"]["fields_complete"] is True
    assert report["provenance"]["rights_review_status"] == "requires_human_review"


def test_incomplete_provenance_is_explicit(tmp_path):
    corpus = tmp_path / "sample.txt"
    corpus.write_text("A small corpus.\n", encoding="utf-8")

    report = audit_text_corpus(corpus, source="Unknown source")

    assert report["provenance"]["fields_complete"] is False
    assert report["provenance"]["license"] == ""
    assert report["provenance"]["permission_basis"] == ""


def test_invalid_utf8_is_rejected(tmp_path):
    corpus = tmp_path / "invalid.txt"
    corpus.write_bytes(b"valid prefix\xff")

    with pytest.raises(ValueError, match="valid UTF-8"):
        audit_text_corpus(corpus)


def test_empty_corpus_is_reported(tmp_path):
    corpus = tmp_path / "empty.txt"
    corpus.write_text(" \n\t\n", encoding="utf-8")

    report = audit_text_corpus(corpus)

    assert report["empty_corpus"] is True
    assert report["nonempty_line_count"] == 0
