"""Validation and lookup helpers for the universal learning/knowledge ontology.

The ontology is taxonomy metadata, not a corpus of educational explanations and
not a training-rights approval.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$")


def load_ontology(path: str | Path = "configs/universal-subject-ontology.json") -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    validate_ontology(data)
    return data


def validate_ontology(data: dict[str, Any]) -> None:
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("ontology must be an object with schema_version=1")
    subjects = data.get("subjects")
    if not isinstance(subjects, list) or not subjects:
        raise ValueError("subjects must be a non-empty list")
    by_id: dict[str, dict[str, Any]] = {}
    for row in subjects:
        if not isinstance(row, dict):
            raise ValueError("each subject must be an object")
        subject_id = row.get("id")
        if not isinstance(subject_id, str) or not ID_RE.fullmatch(subject_id):
            raise ValueError(f"invalid subject id: {subject_id!r}")
        if subject_id in by_id:
            raise ValueError(f"duplicate subject id: {subject_id}")
        if not isinstance(row.get("label"), str) or not row["label"].strip():
            raise ValueError(f"subject {subject_id} needs a label")
        if not isinstance(row.get("aliases", []), list) or not all(isinstance(x, str) for x in row.get("aliases", [])):
            raise ValueError(f"subject {subject_id} aliases must be strings")
        if not isinstance(row.get("levels", []), list) or not all(isinstance(x, str) for x in row.get("levels", [])):
            raise ValueError(f"subject {subject_id} levels must be strings")
        by_id[subject_id] = row
    roots = [row for row in subjects if row.get("parent_id") is None]
    if not roots:
        raise ValueError("ontology must contain at least one root")
    for subject_id, row in by_id.items():
        parent = row.get("parent_id")
        if parent is not None and parent not in by_id:
            raise ValueError(f"subject {subject_id} has missing parent {parent}")
        if parent == subject_id:
            raise ValueError(f"subject {subject_id} cannot parent itself")
    # Detect cycles even in disconnected branches.
    for subject_id in by_id:
        seen: set[str] = set()
        current: str | None = subject_id
        while current is not None:
            if current in seen:
                raise ValueError(f"parent cycle detected at {current}")
            seen.add(current)
            current = by_id[current].get("parent_id")
    frameworks = data.get("frameworks", [])
    if not isinstance(frameworks, list):
        raise ValueError("frameworks must be a list")
    framework_ids = {item.get("id") for item in frameworks if isinstance(item, dict)}
    for crosswalk in data.get("curriculum_crosswalks", []):
        if not isinstance(crosswalk, dict) or crosswalk.get("subject_id") not in by_id:
            raise ValueError("curriculum crosswalk references an unknown subject")
        if crosswalk.get("framework_id") not in framework_ids:
            raise ValueError("curriculum crosswalk references an unknown framework")
    relationships = data.get("relationships", [])
    if not isinstance(relationships, list):
        raise ValueError("relationships must be a list")
    allowed = set(data.get("relationship_types", []))
    for edge in relationships:
        if edge.get("from_id") not in by_id or edge.get("to_id") not in by_id:
            raise ValueError("relationship references an unknown subject")
        if edge.get("type") not in allowed:
            raise ValueError("relationship uses an undeclared type")


def infer_subject_ids(record: dict[str, Any], ontology: dict[str, Any]) -> list[dict[str, Any]]:
    """Conservative lexical tagging; returns evidence and never claims semantic verification."""
    fields = []
    for key in ("title", "label", "description", "abstract", "content_type", "tags", "keywords", "aliases"):
        value = record.get(key)
        if isinstance(value, str):
            fields.append(value)
        elif isinstance(value, list):
            fields.extend(item for item in value if isinstance(item, str))
    text = " ".join(fields).casefold()
    matches = []
    for row in ontology["subjects"]:
        terms = [row["label"], *row.get("aliases", [])]
        matched = []
        for term in terms:
            term = term.strip().casefold()
            if len(term) < 3:
                continue
            pattern = r"(?<![\\w])" + re.escape(term) + r"(?![\\w])"
            if re.search(pattern, text):
                matched.append(term)
        if matched:
            matches.append({"subject_id": row["id"], "matched_terms": sorted(set(matched)),
                            "method": "exact_alias_or_label_match", "verified": False})
    return matches


def infer_subject_ids(record: dict[str, Any], ontology: dict[str, Any]) -> list[dict[str, Any]]:
    """Conservative lexical tagging; returns evidence and never claims semantic verification."""
    fields = []
    for key in ("title", "label", "description", "abstract", "content_type", "tags", "keywords", "aliases"):
        value = record.get(key)
        if isinstance(value, str):
            fields.append(value)
        elif isinstance(value, list):
            fields.extend(item for item in value if isinstance(item, str))
    text = " ".join(fields).casefold()
    matches = []
    for row in ontology["subjects"]:
        terms = [row["label"], *row.get("aliases", [])]
        matched = []
        for term in terms:
            term = term.strip().casefold()
            if len(term) < 3:
                continue
            pattern = r"(?<![\\w])" + re.escape(term) + r"(?![\\w])"
            if re.search(pattern, text):
                matched.append(term)
        if matched:
            matches.append({"subject_id": row["id"], "matched_terms": sorted(set(matched)),
                            "method": "exact_alias_or_label_match", "verified": False})
    return matches


def find_subject(query: str, ontology: dict[str, Any]) -> list[dict[str, Any]]:
    needle = query.strip().casefold()
    if not needle:
        return []
    results = []
    for row in ontology["subjects"]:
        values = [row["id"], row["label"], *row.get("aliases", [])]
        if any(needle == value.casefold() for value in values):
            results.append(row)
    if results:
        return results
    return [
        row for row in ontology["subjects"]
        if any(needle in value.casefold() for value in [row["id"], row["label"], *row.get("aliases", [])])
    ]


def coverage_gaps(covered_subject_ids: set[str], ontology: dict[str, Any], *, limit: int = 50) -> list[dict[str, Any]]:
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500")
    known = {row["id"] for row in ontology["subjects"]}
    unknown = covered_subject_ids - known
    if unknown:
        raise ValueError(f"unknown covered subject ids: {sorted(unknown)}")
    return [
        {"subject_id": row["id"], "label": row["label"], "parent_id": row.get("parent_id"),
         "aliases": row.get("aliases", []), "reason": "no_coverage_signal_yet"}
        for row in ontology["subjects"] if row["id"] not in covered_subject_ids
    ][:limit]
