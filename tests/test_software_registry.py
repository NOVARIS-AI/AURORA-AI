import hashlib
import json

import pytest

from aurora.learning_gate import build_learning_gate_report
from aurora.software_registry import SoftwareRegistryError, register_software_capability


def sha(data):
    return hashlib.sha256(data).hexdigest()


def test_registers_only_exact_aaia_approved_artifact_and_test_report(tmp_path):
    artifact = tmp_path / "capability.py"
    artifact.write_text("def run(): return 'read-only result'\n", encoding="utf-8")
    test_report = tmp_path / "tests.json"
    test_report.write_text('{"passed": true, "tests": 4}\n', encoding="utf-8")
    candidate = {
        "candidate_id": "local-search-v1",
        "kind": "software_capability",
        "evidence": {
            "source_and_version": "local capability v1",
            "content_sha256": sha(artifact.read_bytes()),
            "test_report_sha256": sha(test_report.read_bytes()),
            "provenance": "original project code",
            "permission_basis": "project-owned code",
            "privacy_review": "passed",
            "safety_review": "passed",
            "quality_review": "passed",
            "human_review": "approved",
            "evaluation_plan": "independent capability test suite",
            "least_privilege_review": "passed",
        },
    }
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(json.dumps(build_learning_gate_report([candidate])), encoding="utf-8")
    record = register_software_capability(
        artifact, test_report, gate_path, tmp_path / "software.jsonl",
        capability_id="local-search", version="1.0", description="Read-only local search",
    )
    assert record["status"] == "approved_staged_not_deployed"
    assert record["execution_or_installation_performed"] is False
    assert record["permissions_granted"] is False


def test_rejects_changed_test_report_even_if_artifact_is_approved(tmp_path):
    artifact = tmp_path / "capability.py"
    artifact.write_text("pass\n", encoding="utf-8")
    test_report = tmp_path / "tests.json"
    test_report.write_text('{"passed": true}\n', encoding="utf-8")
    evidence = {
        "source_and_version": "v1", "content_sha256": sha(artifact.read_bytes()),
        "test_report_sha256": sha(test_report.read_bytes()), "provenance": "project code",
        "permission_basis": "project-owned", "privacy_review": "passed",
        "safety_review": "passed", "quality_review": "passed", "human_review": "approved",
        "evaluation_plan": "independent tests", "least_privilege_review": "passed",
    }
    gate = build_learning_gate_report([{"candidate_id": "x", "kind": "software_capability", "evidence": evidence}])
    gate_path = tmp_path / "gate.json"
    gate_path.write_text(json.dumps(gate), encoding="utf-8")
    test_report.write_text('{"passed": false}\n', encoding="utf-8")
    with pytest.raises(SoftwareRegistryError, match="do not match"):
        register_software_capability(
            artifact, test_report, gate_path, tmp_path / "registry.jsonl",
            capability_id="x", version="1", description="test",
        )
