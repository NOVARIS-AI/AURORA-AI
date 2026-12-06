"""Inventory the text Knowledge Ocean without promoting records into training.

This is an observability report: it counts provenance, duplicates, rights states,
and intake errors. It never creates a training corpus or approves any sample.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def build_text_ocean_inventory(root_dir: str | Path) -> dict[str, Any]:
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise ValueError("Knowledge Ocean root directory does not exist.")

    files: list[dict[str, Any]] = []
    providers: Counter[str] = Counter()
    source_ids: Counter[str] = Counter()
    dois: Counter[str] = Counter()
    content_hashes: Counter[str] = Counter()
    rights_states: Counter[str] = Counter()
    privacy_states: Counter[str] = Counter()
    training_states: Counter[str] = Counter()
    totals = {
        "records_seen": 0,
        "malformed_jsonl_rows": 0,
        "records_with_source_id": 0,
        "metadata_only_records": 0,
        "records_with_text_payload": 0,
        "full_text_fetched_records": 0,
        "records_marked_training_approved_in_source": 0,
    }

    for path in sorted(root.rglob("*.jsonl")):
        relative = path.relative_to(root).as_posix()
        file_records = 0
        file_errors = 0
        file_providers: Counter[str] = Counter()
        try:
            stream = path.open("r", encoding="utf-8")
        except OSError:
            files.append({"path": relative, "status": "unreadable", "records": 0})
            continue
        with stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    file_errors += 1
                    totals["malformed_jsonl_rows"] += 1
                    continue
                if not isinstance(row, dict):
                    file_errors += 1
                    totals["malformed_jsonl_rows"] += 1
                    continue
                file_records += 1
                totals["records_seen"] += 1
                provider = row.get("provider")
                if isinstance(provider, str) and provider.strip():
                    providers[provider] += 1
                    file_providers[provider] += 1
                source_id = row.get("source_id")
                if isinstance(source_id, str) and source_id.strip():
                    source_ids[source_id] += 1
                    totals["records_with_source_id"] += 1
                doi = row.get("doi")
                if isinstance(doi, str) and doi.strip():
                    dois[doi.lower().removeprefix("https://doi.org/")] += 1
                digest = row.get("content_sha256")
                if isinstance(digest, str) and len(digest) == 64:
                    content_hashes[digest] += 1
                if row.get("metadata_only") is True:
                    totals["metadata_only_records"] += 1
                has_inline_text = any(
                    isinstance(row.get(key), str) and row.get(key).strip()
                    for key in ("content", "definition_text")
                )
                has_safe_text_file = False
                relative_text_path = row.get("relative_path")
                if isinstance(relative_text_path, str) and relative_text_path.strip():
                    text_path = (path.parent / relative_text_path).resolve()
                    has_safe_text_file = root in text_path.parents and text_path.is_file()
                if has_inline_text or has_safe_text_file:
                    totals["records_with_text_payload"] += 1
                if row.get("full_text_fetched") is True:
                    totals["full_text_fetched_records"] += 1
                if row.get("training_approved") is True:
                    totals["records_marked_training_approved_in_source"] += 1
                for counter, key in (
                    (rights_states, "rights_status"),
                    (privacy_states, "privacy_status"),
                    (training_states, "training_status"),
                ):
                    value = row.get(key)
                    if isinstance(value, str) and value.strip():
                        counter[value] += 1
        files.append({
            "path": relative,
            "status": "read_with_errors" if file_errors else "read",
            "records": file_records,
            "malformed_rows": file_errors,
            "providers": dict(file_providers),
        })

    def duplicate_groups(counter: Counter[str]) -> int:
        return sum(1 for count in counter.values() if count > 1)

    audit_path = root / "europe-pmc-fulltext" / "fulltext-candidate-audit.json"
    europe_pmc_audit: dict[str, Any] = {"status": "not_available"}
    if audit_path.is_file():
        try:
            candidate_audit = json.loads(audit_path.read_text(encoding="utf-8"))
            europe_pmc_audit = {
                "status": candidate_audit.get("status", "unknown"),
                "records_checked": candidate_audit.get("records_checked", 0),
                "records_rejected": candidate_audit.get("records_rejected", 0),
            }
        except (OSError, json.JSONDecodeError):
            europe_pmc_audit = {"status": "unreadable"}

    candidate_pack: dict[str, Any] = {"status": "not_available", "candidate_count": 0, "candidate_bytes": 0, "training_approved_count": 0, "hashes_verified": 0, "hash_mismatches": 0}
    manifest_path = root / "text-candidate-pack" / "candidate-manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            samples = manifest.get("samples", [])
            verified = mismatches = candidate_bytes = approved = 0
            for sample in samples if isinstance(samples, list) else []:
                if not isinstance(sample, dict):
                    continue
                candidate_bytes += int(sample.get("byte_count") or 0)
                approved += int(sample.get("training_approved") is True)
                rel = sample.get("path")
                expected = sample.get("content_sha256")
                candidate_path = root / "text-candidate-pack" / str(rel) if isinstance(rel, str) else None
                if candidate_path and candidate_path.is_file() and isinstance(expected, str):
                    actual = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
                    if actual == expected:
                        verified += 1
                    else:
                        mismatches += 1
            candidate_pack = {
                "status": "read",
                "candidate_count": int(manifest.get("candidate_count") or len(samples)),
                "candidate_bytes": candidate_bytes,
                "training_approved_count": approved,
                "hashes_verified": verified,
                "hash_mismatches": mismatches,
            }
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            candidate_pack = {"status": "unreadable", "candidate_count": 0, "candidate_bytes": 0, "training_approved_count": 0, "hashes_verified": 0, "hash_mismatches": 0}

    total = totals["records_seen"]
    return {
        "schema_version": 1,
        "pipeline": "AURORA_TEXT_KNOWLEDGE_OCEAN_INVENTORY_V1",
        "status": "inventory_completed" if totals["malformed_jsonl_rows"] == 0 else "inventory_completed_with_malformed_rows",
        "root": str(root),
        "totals": totals,
        "unique_provider_names": len(providers),
        "unique_source_ids": len(source_ids),
        "duplicate_source_id_groups": duplicate_groups(source_ids),
        "unique_dois": len(dois),
        "duplicate_doi_groups": duplicate_groups(dois),
        "unique_content_hashes": len(content_hashes),
        "duplicate_content_hash_groups": duplicate_groups(content_hashes),
        "providers": dict(providers.most_common()),
        "rights_states": dict(rights_states),
        "privacy_states": dict(privacy_states),
        "training_states": dict(training_states),
        "europe_pmc_candidate_audit": europe_pmc_audit,
        "candidate_pack": candidate_pack,
        "files": files,
        "training_readiness": {
            "training_approved": False,
            "training_started": False,
            "weights_changed": False,
            "training_corpus_created": False,
            "reason": "Inventory is observational only; each sample still needs exact rights, privacy, safety, quality and corpus-preflight evidence."
        },
        "note": (
            "records_with_text_payload detects inline content, definitions, or safe in-root text files; "
            "full_text_fetched_records counts only the explicit source flag. Counts do not establish "
            "factual correctness, source independence, legal permission, privacy clearance, or training "
            "suitability. Metadata records are discovery leads, not training text."
        ),
    }
