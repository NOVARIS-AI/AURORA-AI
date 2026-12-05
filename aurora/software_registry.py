"""Append-only registry for software capabilities that passed AAIA review.

Registration records code and test-report hashes. It does not execute or install
the artifact; deployment and permissions remain separate, explicit operations.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aurora.learning_gate import LearningGateError, verify_learning_gate_approval


class SoftwareRegistryError(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def register_software_capability(
    artifact_path: str | Path,
    test_report_path: str | Path,
    aaia_gate_report_path: str | Path,
    registry_path: str | Path,
    *,
    capability_id: str,
    version: str,
    description: str,
    kind: str = "software_capability",
) -> dict[str, Any]:
    """Register a tested software artifact only with an exact matching AAIA receipt."""
    if kind not in {"software_capability", "tool_trace"}:
        raise SoftwareRegistryError("kind must be software_capability or tool_trace.")
    if not all(isinstance(value, str) and value.strip() for value in (capability_id, version, description)):
        raise SoftwareRegistryError("Capability ID, version and description are required.")
    artifact = Path(artifact_path)
    test_report = Path(test_report_path)
    if not artifact.is_file() or not test_report.is_file():
        raise SoftwareRegistryError("Artifact and test report must both exist.")
    artifact_hash = _sha256(artifact)
    test_hash = _sha256(test_report)
    try:
        receipt = verify_learning_gate_approval(
            str(aaia_gate_report_path),
            kind=kind,
            content_sha256=artifact_hash,
        )
    except LearningGateError as exc:
        raise SoftwareRegistryError(str(exc)) from exc
    if receipt.get("test_report_sha256") != test_hash:
        raise SoftwareRegistryError("Test report bytes do not match the test-report hash approved by AAIA.")
    try:
        test_payload = json.loads(test_report.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SoftwareRegistryError("Automated test report must be valid UTF-8 JSON.") from exc
    if not isinstance(test_payload, dict) or test_payload.get("passed") is not True:
        raise SoftwareRegistryError("Automated test report must explicitly contain passed: true.")
    if test_payload.get("failed", 0) != 0:
        raise SoftwareRegistryError("Automated test report records failed tests.")
    if "tests" in test_payload and (not isinstance(test_payload["tests"], int) or test_payload["tests"] < 1):
        raise SoftwareRegistryError("Automated test report must record at least one test.")

    registry = Path(registry_path)
    records = []
    if registry.exists():
        for line_number, line in enumerate(registry.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SoftwareRegistryError(f"Invalid registry JSON on line {line_number}.") from exc
            if not isinstance(record, dict):
                raise SoftwareRegistryError(f"Invalid registry record on line {line_number}.")
            records.append(record)
    if any(item.get("artifact_sha256") == artifact_hash for item in records):
        raise SoftwareRegistryError("This exact artifact is already registered.")
    record = {
        "schema_version": 1,
        "capability_id": capability_id.strip(),
        "version": version.strip(),
        "description": description.strip(),
        "kind": kind,
        "artifact_path": str(artifact),
        "artifact_sha256": artifact_hash,
        "test_report_path": str(test_report),
        "test_report_sha256": test_hash,
        "aaia_candidate_sha256": receipt["candidate_sha256"],
        "aaia_decision": receipt["decision"],
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "status": "approved_staged_not_deployed",
        "execution_or_installation_performed": False,
        "permissions_granted": False,
    }
    registry.parent.mkdir(parents=True, exist_ok=True)
    with registry.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    return record
