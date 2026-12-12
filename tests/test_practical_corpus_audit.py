from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDITOR = ROOT / "scripts" / "audit_practical_corpus.py"


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def row(source_id: str, revision: str, prompt: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "Be accurate."},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "A reviewed answer."},
        ],
        "metadata": {"source_id": source_id, "source_revision": revision},
    }


def make_data(root: Path) -> None:
    root.mkdir()
    write_rows(root / "train.jsonl", [row("source-a", "rev-a", "train prompt A"), row("source-b", "rev-b", "train prompt B")])
    write_rows(root / "validation.jsonl", [row("source-a", "rev-a", "validation prompt")])
    write_rows(root / "test.jsonl", [row("source-b", "rev-b", "test prompt")])
    write_rows(root / "eval_tasks.jsonl", [{"task_id": "eval-1", "prompt": "held out prompt"}])


def approved_policy(path: Path) -> None:
    def entry(revision: str) -> dict:
        return {
            "source_revision": revision,
            "license_id": "CC-BY-4.0",
            "permission_basis": "Verified source terms explicitly permit model training; attribution obligations documented.",
            "rights_evidence": "https://example.org/rights-review",
            "reviewed_by": "reviewer@example.org",
            "reviewed_at": "2026-12-10",
            "privacy_reviewed": True,
            "training_authorized": True,
        }
    policy = {
        "schema_version": 1,
        "minimum_distinct_sources": 2,
        "minimum_training_examples": 1,
        "sources": {"source-a": entry("rev-a"), "source-b": entry("rev-b")},
    }
    path.write_text(json.dumps(policy), encoding="utf-8")


def run_audit(data: Path, policy: Path, output: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(AUDITOR), "--data-dir", str(data),
         "--source-policy", str(policy), "--output", str(output)],
        cwd=ROOT, capture_output=True, text=True,
    )


def test_empty_source_register_blocks_training(tmp_path: Path) -> None:
    data = tmp_path / "data"
    make_data(data)
    policy = ROOT / "configs" / "practical-corpus-source-policy.json"
    output = tmp_path / "audit.json"
    result = run_audit(data, policy, output)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result.returncode == 2
    assert report["audit_status"] == "blocked"
    assert report["training_authorized"] is False


def test_reviewed_sources_pass_and_fingerprint_splits(tmp_path: Path) -> None:
    data = tmp_path / "data"
    make_data(data)
    policy = tmp_path / "source-policy.json"
    approved_policy(policy)
    output = tmp_path / "audit.json"
    result = run_audit(data, policy, output)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result.returncode == 0, result.stderr + result.stdout
    assert report["audit_status"] == "passed"
    assert report["training_authorized"] is True
    assert report["instruction_examples"] == 4
    assert set(report["source_counts"]) == {"source-a", "source-b"}
    assert set(report["sha256"]) == {"train.jsonl", "validation.jsonl", "test.jsonl", "eval_tasks.jsonl"}


def test_unreviewed_source_and_split_leakage_block_training(tmp_path: Path) -> None:
    data = tmp_path / "data"
    make_data(data)
    # Put an exact training prompt into validation.
    write_rows(data / "validation.jsonl", [row("source-a", "rev-a", "train prompt A")])
    policy = tmp_path / "source-policy.json"
    approved_policy(policy)
    output = tmp_path / "audit.json"
    result = run_audit(data, policy, output)
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result.returncode == 2
    assert report["training_authorized"] is False
    assert any("leakage" in error for error in report["errors"])
