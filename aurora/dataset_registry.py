"""Append-only registry for audited local datasets.

Registration records provenance claims and intended use; it never certifies rights.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aurora.dataset_audit import audit_text_corpus

_ALLOWED_SPLITS = {"train", "validation", "test", "knowledge"}


class DatasetRegistryError(ValueError):
    """Raised when a dataset cannot safely be added to the registry."""


def _read_registry(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetRegistryError(
                f"Registry has invalid JSON on line {line_number}: {exc}"
            ) from exc
        if not isinstance(record, dict) or not isinstance(record.get("sha256"), str):
            raise DatasetRegistryError(
                f"Registry line {line_number} is not a valid dataset record."
            )
        records.append(record)
    return records


def register_dataset(
    dataset_path: str | Path,
    registry_path: str | Path,
    *,
    source: str,
    license_name: str,
    permission_basis: str,
    intended_use: str,
    split: str,
) -> dict[str, Any]:
    """Audit and append one dataset record, rejecting duplicate content hashes."""
    split = split.strip().lower()
    if split not in _ALLOWED_SPLITS:
        raise DatasetRegistryError(
            f"Invalid split {split!r}; choose one of: {', '.join(sorted(_ALLOWED_SPLITS))}."
        )
    if not intended_use.strip():
        raise DatasetRegistryError("Intended use must be provided.")
    audit = audit_text_corpus(
        dataset_path,
        source=source,
        license_name=license_name,
        permission_basis=permission_basis,
    )
    if audit["empty_corpus"]:
        raise DatasetRegistryError("Empty datasets cannot be registered.")
    if not audit["provenance"]["fields_complete"]:
        raise DatasetRegistryError(
            "Source, licence, and permission basis are required before registration."
        )

    registry = Path(registry_path)
    records = _read_registry(registry)
    digest = audit["sha256"]
    existing = next((item for item in records if item["sha256"] == digest), None)
    if existing:
        raise DatasetRegistryError(
            "This exact dataset content is already registered "
            f"under split {existing.get('split', 'unknown')!r}; "
            "one content hash cannot be assigned to multiple entries or splits."
        )

    record = {
        "manifest_version": 1,
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": audit["dataset_name"],
        "dataset_path": str(Path(dataset_path)),
        "sha256": digest,
        "split": split,
        "intended_use": intended_use.strip(),
        "provenance": audit["provenance"],
        "audit_summary": {
            "bytes": audit["bytes"],
            "characters": audit["characters"],
            "line_count": audit["line_count"],
            "nonempty_line_count": audit["nonempty_line_count"],
            "unique_nonempty_line_count": audit["unique_nonempty_line_count"],
            "duplicate_nonempty_line_count": audit["duplicate_nonempty_line_count"],
            "utf8_valid": audit["utf8_valid"],
        },
        "rights_review_status": "requires_human_review",
        "status": "registered_pending_human_rights_review",
    }
    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    return record


def list_registered_datasets(registry_path: str | Path) -> list[dict[str, Any]]:
    """Return registry records in insertion order."""
    return _read_registry(Path(registry_path))
