"""Deterministic first-stage Knowledge River processing for registered local corpora.

This module organises text and preserves evidence pointers. It does not verify truth,
infer semantic contradictions, or grant permission to train on source material.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aurora.dataset_registry import list_registered_datasets
from aurora.learning_gate import LearningGateError, verify_learning_gate_approval

_WORD_RE = re.compile(r"[\w'-]+", re.UNICODE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but",
    "by", "can", "could", "did", "do", "does", "for", "from", "had",
    "has", "have", "he", "her", "hers", "him", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "may", "might", "more", "most",
    "not", "of", "on", "or", "our", "out", "she", "should", "so", "some",
    "such", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "to", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "would",
    "you", "your",
}


class KnowledgeRiverError(ValueError):
    """Raised when registered source material cannot be processed safely."""


def _normalise(text: str) -> str:
    return " ".join(text.replace("\u00a0", " ").split())


def _words(text: str) -> list[str]:
    return [word.lower() for word in _WORD_RE.findall(text)]


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _segments(text: str) -> list[tuple[int, str]]:
    """Split on blank lines, retaining the first one-based source line number."""
    lines = text.splitlines()
    output: list[tuple[int, str]] = []
    buffer: list[str] = []
    start_line = 1
    for line_number, line in enumerate(lines, 1):
        if line.strip():
            if not buffer:
                start_line = line_number
            buffer.append(line.strip())
        elif buffer:
            output.append((start_line, _normalise(" ".join(buffer))))
            buffer = []
    if buffer:
        output.append((start_line, _normalise(" ".join(buffer))))
    return output


def _topic_groups(segments: list[dict[str, Any]], top_terms: int = 12) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    for segment in segments:
        counts.update(
            word for word in _words(segment["text"])
            if len(word) > 2 and word not in _STOPWORDS
        )
    terms = [term for term, _ in counts.most_common(top_terms)]
    groups: dict[str, list[str]] = defaultdict(list)
    for term in terms:
        groups[f"keyword:{term}"] = [
            item["segment_id"] for item in segments if term in _words(item["text"])
        ]
    return [
        {"group_id": key, "method": "shared_keyword_heuristic", "segment_ids": ids}
        for key, ids in groups.items()
    ]


def process_knowledge_river(
    registry_path: str | Path,
    output_path: str | Path,
    *,
    aaia_gate_report_path: str | Path | None = None,
    splits: tuple[str, ...] = ("knowledge",),
) -> dict[str, Any]:
    """Process registered datasets into a provenance-linked, unverified knowledge bundle."""
    allowed = {"train", "validation", "test", "knowledge"}
    if not splits or any(split not in allowed for split in splits):
        raise KnowledgeRiverError("Splits must be a non-empty subset of train, validation, test, knowledge.")

    registry = list_registered_datasets(registry_path)
    selected = [item for item in registry if item.get("split") in splits]
    if not selected:
        raise KnowledgeRiverError(
            f"No registered datasets found for split(s): {', '.join(splits)}."
        )
    if aaia_gate_report_path is None:
        raise KnowledgeRiverError("An AAIA gate report is required before Knowledge River intake.")

    segments: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    duplicate_links: list[dict[str, str]] = []
    source_records: list[dict[str, Any]] = []
    for record in selected:
        source_path = Path(record["dataset_path"])
        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            raise KnowledgeRiverError(f"Cannot read registered dataset {source_path}: {exc}") from exc
        actual_hash = hashlib.sha256(raw).hexdigest()
        if actual_hash != record.get("sha256"):
            raise KnowledgeRiverError(
                f"Dataset changed since registration: {source_path}. Re-audit and register the new version."
            )
        try:
            verify_learning_gate_approval(
                str(aaia_gate_report_path),
                kind="knowledge_candidate",
                content_sha256=actual_hash,
            )
        except LearningGateError as exc:
            raise KnowledgeRiverError(
                f"Knowledge source {source_path} has not passed AAIA intake: {exc}"
            ) from exc
        try:
            decoded = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise KnowledgeRiverError(f"Registered dataset is no longer valid UTF-8: {source_path}") from exc

        source_id = f"source:{actual_hash[:16]}"
        source_records.append({
            "source_id": source_id,
            "dataset_name": record.get("dataset_name"),
            "sha256": actual_hash,
            "split": record.get("split"),
            "provenance": record.get("provenance", {}),
            "rights_review_status": record.get("rights_review_status", "unknown"),
            "status": record.get("status", "unknown"),
        })
        for line_number, paragraph in _segments(decoded):
            paragraph_hash = _content_hash(paragraph)
            if paragraph_hash in seen:
                duplicate_links.append({
                    "duplicate_source_id": source_id,
                    "duplicate_of_segment_id": seen[paragraph_hash],
                    "content_sha256": paragraph_hash,
                })
                continue
            segment_id = f"segment:{paragraph_hash[:16]}"
            seen[paragraph_hash] = segment_id
            segments.append({
                "segment_id": segment_id,
                "source_id": source_id,
                "source_line_start": line_number,
                "text": paragraph,
                "content_sha256": paragraph_hash,
            })

    candidate_claims: list[dict[str, Any]] = []
    for segment in segments:
        for sentence_index, sentence in enumerate(_SENTENCE_RE.split(segment["text"]), 1):
            sentence = _normalise(sentence)
            if len(_words(sentence)) < 4:
                continue
            candidate_claims.append({
                "claim_id": f"candidate:{_content_hash(sentence)[:16]}",
                "text": sentence,
                "segment_id": segment["segment_id"],
                "source_id": segment["source_id"],
                "sentence_index": sentence_index,
                "evidence_status": "unverified",
                "verification_note": "Sentence extraction is heuristic; this is not a verified factual claim.",
            })

    topic_groups = _topic_groups(segments)
    bundle = {
        "schema_version": 1,
        "pipeline": "aurora_knowledge_river_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selected_splits": list(splits),
        "processing_policy": {
            "normalisation": "UTF-8 paragraphs joined with single spaces; repeated whitespace collapsed",
            "deduplication": "exact normalised paragraph SHA-256",
            "grouping": "top shared keywords; heuristic, not semantic clustering",
            "claim_extraction": "sentence splitting heuristic; candidates remain unverified",
            "contradiction_detection": "not implemented",
            "truth_verification": "not implemented",
            "training_eligibility": "not granted by this pipeline; separate training gate and dataset review required",
            "aaia_gate": "every selected source must have an exact-hash knowledge_candidate approval",
        },
        "sources": source_records,
        "segments": segments,
        "duplicate_links": duplicate_links,
        "topic_groups": topic_groups,
        "candidate_claims": candidate_claims,
        "summary": {
            "source_count": len(source_records),
            "unique_segment_count": len(segments),
            "exact_duplicate_segment_count": len(duplicate_links),
            "topic_group_count": len(topic_groups),
            "candidate_claim_count": len(candidate_claims),
            "all_claims_unverified": True,
            "sources_pending_rights_review": sum(
                source.get("rights_review_status") != "approved" for source in source_records
            ),
        },
    }

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return bundle
