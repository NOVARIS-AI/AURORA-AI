"""Provenance-aware, non-destructive audits for plain-text training corpora."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


_MISSING = {"", "unspecified", "unknown", "not provided", "n/a"}


def _present(value: str) -> bool:
    return value.strip().lower() not in _MISSING


def audit_text_corpus(
    path: str | Path,
    *,
    source: str = "",
    license_name: str = "",
    permission_basis: str = "",
) -> dict[str, Any]:
    """Audit UTF-8 text and record provenance claims without certifying legal rights.

    Duplicate detection is exact after trimming surrounding whitespace on each
    non-empty line. It is not semantic deduplication and does not inspect licence
    terms, website policies, personal data, or copyright status.
    """
    corpus_path = Path(path)
    raw = corpus_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()

    try:
        decoded = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Corpus is not valid UTF-8: {exc}") from exc

    nonempty_lines = [line.strip() for line in decoded.splitlines() if line.strip()]
    unique_lines = set(nonempty_lines)
    duplicate_lines = len(nonempty_lines) - len(unique_lines)
    provenance = {
        "source": source.strip(),
        "license": license_name.strip(),
        "permission_basis": permission_basis.strip(),
    }
    provenance_complete = all(_present(value) for value in provenance.values())

    return {
        "schema_version": 1,
        "dataset_name": corpus_path.name,
        "sha256": digest,
        "bytes": len(raw),
        "characters": len(decoded),
        "line_count": len(decoded.splitlines()),
        "nonempty_line_count": len(nonempty_lines),
        "unique_nonempty_line_count": len(unique_lines),
        "duplicate_nonempty_line_count": duplicate_lines,
        "empty_or_whitespace_line_count": len(decoded.splitlines()) - len(nonempty_lines),
        "empty_corpus": not bool(decoded.strip()),
        "utf8_valid": True,
        "provenance": {
            **provenance,
            "fields_complete": provenance_complete,
            "rights_review_status": "requires_human_review",
        },
        "limitations": [
            "This audit does not verify that source, licence, or permission claims are true.",
            "A complete provenance record is not legal clearance.",
            "Duplicate detection only compares exact non-empty lines after trimming surrounding whitespace.",
            "This audit does not detect paraphrases, semantic duplicates, personal data, or unsafe content.",
        ],
    }
