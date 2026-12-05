"""Deterministic, provenance-preserving curation for registered local text datasets.

This stage cleans document boundaries and exact duplicates. It does not acquire
web data, certify rights, judge factual quality, or approve training eligibility.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aurora.dataset_registry import list_registered_datasets

_ALLOWED_SPLITS = {"train", "validation", "test"}
_PARAGRAPH_SEPARATOR = re.compile(r"\n\s*\n+")


class DatasetCurationError(ValueError):
    """Raised when a dataset cannot be curated without violating safeguards."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalise_document(text: str) -> str:
    return " ".join(text.replace("\u00a0", " ").split())


def _extract_documents(text: str) -> list[tuple[int, str]]:
    """Return normalised paragraphs and their first one-based source line."""
    lines = text.splitlines()
    documents: list[tuple[int, str]] = []
    current: list[str] = []
    start_line = 1
    for line_number, line in enumerate(lines, 1):
        if line.strip():
            if not current:
                start_line = line_number
            current.append(line.strip())
        elif current:
            document = _normalise_document(" ".join(current))
            if document:
                documents.append((start_line, document))
            current = []
    if current:
        document = _normalise_document(" ".join(current))
        if document:
            documents.append((start_line, document))
    return documents


def curate_registered_datasets(
    registry_path: str | Path,
    output_dir: str | Path,
    *,
    splits: tuple[str, ...] = ("train", "validation", "test"),
) -> dict[str, Any]:
    """Curate registered splits into text files and provenance JSONL manifests.

    Exact duplicate documents within one split are kept once and linked to all
    duplicate sources. Exact document matches across different splits are
    rejected to prevent obvious train/evaluation leakage.
    """
    if not splits or any(split not in _ALLOWED_SPLITS for split in splits):
        raise DatasetCurationError(
            "Splits must be a non-empty subset of train, validation, test."
        )
    if len(set(splits)) != len(splits):
        raise DatasetCurationError("A split may only be selected once.")

    records = list_registered_datasets(registry_path)
    selected = [record for record in records if record.get("split") in splits]
    if not selected:
        raise DatasetCurationError(
            f"No registered datasets found for split(s): {', '.join(splits)}."
        )

    curated: dict[str, list[dict[str, Any]]] = {split: [] for split in splits}
    seen_by_split: dict[str, dict[str, str]] = {split: {} for split in splits}
    first_split_by_hash: dict[str, str] = {}
    duplicate_links: list[dict[str, str]] = []
    source_summaries: list[dict[str, Any]] = []

    for record in selected:
        source_path = Path(record["dataset_path"])
        try:
            raw = source_path.read_bytes()
        except OSError as exc:
            raise DatasetCurationError(
                f"Cannot read registered dataset {source_path}: {exc}"
            ) from exc

        actual_hash = _sha256(raw)
        if actual_hash != record.get("sha256"):
            raise DatasetCurationError(
                f"Dataset changed since registration: {source_path}. "
                "Re-audit and register the new version."
            )
        try:
            decoded = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise DatasetCurationError(
                f"Registered dataset is not valid UTF-8: {source_path}"
            ) from exc

        split = record["split"]
        source_id = f"source:{actual_hash[:16]}"
        documents = _extract_documents(decoded)
        source_summaries.append({
            "source_id": source_id,
            "dataset_name": record.get("dataset_name", source_path.name),
            "dataset_sha256": actual_hash,
            "split": split,
            "document_count_before_deduplication": len(documents),
            "provenance": record.get("provenance", {}),
            "rights_review_status": record.get(
                "rights_review_status", "requires_human_review"
            ),
            "status": record.get("status", "unknown"),
        })

        for line_start, document in documents:
            document_hash = _sha256(document.encode("utf-8"))
            prior_split = first_split_by_hash.get(document_hash)
            if prior_split is not None and prior_split != split:
                raise DatasetCurationError(
                    "Exact document leakage detected across splits "
                    f"{prior_split!r} and {split!r} "
                    f"(content hash {document_hash}). Curate source-level splits "
                    "before proceeding; do not move the document automatically."
                )
            first_split_by_hash[document_hash] = split

            prior_document_id = seen_by_split[split].get(document_hash)
            if prior_document_id is not None:
                duplicate_links.append({
                    "split": split,
                    "duplicate_source_id": source_id,
                    "duplicate_of_document_id": prior_document_id,
                    "content_sha256": document_hash,
                })
                continue

            document_id = f"document:{document_hash[:20]}"
            seen_by_split[split][document_hash] = document_id
            curated[split].append({
                "document_id": document_id,
                "source_id": source_id,
                "dataset_name": record.get("dataset_name", source_path.name),
                "dataset_sha256": actual_hash,
                "source_line_start": line_start,
                "split": split,
                "content_sha256": document_hash,
                "text": document,
                "provenance": record.get("provenance", {}),
                "rights_review_status": record.get(
                    "rights_review_status", "requires_human_review"
                ),
                "training_eligibility": "not_assessed",
            })

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    split_summaries: dict[str, Any] = {}
    for split, documents in curated.items():
        text_path = destination / f"{split}.txt"
        manifest_path = destination / f"{split}.manifest.jsonl"
        text_path.write_text(
            "\n\n".join(item["text"] for item in documents)
            + ("\n" if documents else ""),
            encoding="utf-8",
        )
        with manifest_path.open("w", encoding="utf-8") as handle:
            for item in documents:
                handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
        split_summaries[split] = {
            "unique_document_count": len(documents),
            "text_file": str(text_path),
            "manifest_file": str(manifest_path),
        }

    report = {
        "schema_version": 1,
        "pipeline": "aurora_dataset_curation_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selected_splits": list(splits),
        "policy": {
            "acquisition": "local registered files only; no network access",
            "document_boundary": "blank-line-separated paragraphs",
            "normalisation": "UTF-8; non-breaking spaces replaced; internal whitespace collapsed",
            "deduplication": "exact SHA-256 of normalised document text",
            "cross_split_leakage": "exact document matches across selected splits cause a hard error",
            "semantic_deduplication": "not implemented",
            "language_detection": "not implemented; language remains unspecified",
            "domain_classification": "not implemented; domain remains unspecified",
            "factual_quality_review": "not implemented",
            "rights_clearance": "not granted; human review remains required",
            "training_eligibility": "not granted by curation",
        },
        "sources": source_summaries,
        "splits": split_summaries,
        "duplicate_links": duplicate_links,
        "summary": {
            "source_count": len(source_summaries),
            "unique_document_count": sum(len(items) for items in curated.values()),
            "exact_duplicate_document_count": len(duplicate_links),
            "sources_pending_rights_review": sum(
                source["rights_review_status"] != "approved"
                for source in source_summaries
            ),
            "training_eligibility_granted": False,
        },
    }
    report_path = destination / "curation-report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report["report_file"] = str(report_path)
    return report
