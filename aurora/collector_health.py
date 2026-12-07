"""Track Knowledge Ocean collector health and record-level freshness.

The tracker compares stable, one-way fingerprints with the previous cached state.
It reports collection activity; it never changes rights or training approvals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXCLUDED = {"collector-health-history.jsonl", "collector-health-state.json"}


def _fingerprint(row: Any) -> str:
    if isinstance(row, dict):
        identity = None
        for key in ("source_id", "doi", "url", "uri", "id", "qid", "page_id"):
            value = row.get(key)
            if isinstance(value, (str, int)) and str(value).strip():
                identity = f"{key}:{str(value).strip().lower()}"
                break
        if identity is not None:
            content_digest = row.get("content_sha256")
            if not (isinstance(content_digest, str) and len(content_digest) == 64):
                payload = next((row.get(key) for key in ("content", "definition_text", "text", "abstract") if isinstance(row.get(key), str) and row.get(key).strip()), None)
                if payload is not None:
                    content_digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            if isinstance(content_digest, str) and content_digest:
                raw = f"{identity}|payload:{content_digest}".encode("utf-8")
            else:
                raw = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
        else:
            raw = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8")
    else:
        raw = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def build_collector_health(
    root_dir: str | Path,
    *,
    state_path: str | Path,
    event: str = "unknown",
    run_id: str = "",
    run_attempt: str = "1",
    commit_sha: str = "",
    run_status: str = "success",
    now: datetime | None = None,
    max_fingerprints: int = 250_000,
) -> dict[str, Any]:
    root = Path(root_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    state_file = Path(state_path)
    state_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        previous = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    except (OSError, json.JSONDecodeError):
        previous = {}
    previous_seen = set(previous.get("seen_fingerprints", []))
    prior_success = previous.get("last_successful_run")
    previous_run_id = previous.get("last_run_id")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    created = now.astimezone(timezone.utc).isoformat()
    current_seen: set[str] = set()
    files: list[dict[str, Any]] = []
    malformed = 0
    total = 0
    new_count = 0

    for path in sorted(root.rglob("*.jsonl")):
        if path.name in EXCLUDED or "collector-health" in path.parts:
            continue
        relative = path.relative_to(root).as_posix()
        file_count = file_bad = file_new = 0
        fingerprints: set[str] = set()
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        file_bad += 1
                        malformed += 1
                        continue
                    fingerprint = _fingerprint(row)
                    file_count += 1
                    fingerprints.add(fingerprint)
                    current_seen.add(fingerprint)
                    if fingerprint not in previous_seen:
                        file_new += 1
        except OSError:
            files.append({"path": relative, "status": "unreadable", "records": 0})
            continue
        total += file_count
        new_count += file_new
        stat = path.stat()
        mtime = datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()
        files.append({
            "path": relative,
            "status": "read_with_errors" if file_bad else "read",
            "records_seen": file_count,
            "unique_records_in_file": len(fingerprints),
            "new_vs_previous_successful_snapshot": file_new,
            "last_modified_utc": mtime,
            "age_seconds_at_collection": max(0, int((now.timestamp() - stat.st_mtime))),
        })

    successful = run_status == "success"
    history_entry = {
        "created_at": created,
        "event": event,
        "run_id": str(run_id),
        "run_attempt": str(run_attempt),
        "commit_sha": commit_sha,
        "status": run_status,
        "records_seen": total,
        "new_unique_records": new_count,
        "files_seen": len(files),
        "malformed_jsonl_rows": malformed,
    }
    history_path = state_file.parent / "collector-health-history.jsonl"
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(history_entry, sort_keys=True) + "\n")

    merged_seen = previous_seen | current_seen
    if len(merged_seen) > max_fingerprints:
        # Deterministic cap. A bounded cache must not grow without limit.
        merged_seen = set(sorted(merged_seen)[-max_fingerprints:])
    state = {
        "schema_version": 1,
        "seen_fingerprints": sorted(merged_seen),
        "last_run_id": str(run_id),
        "last_run_at": created,
        "last_run_status": run_status,
        "last_successful_run": history_entry if successful else prior_success,
    }
    state_file.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    report = {
        "schema_version": 1,
        "pipeline": "AURORA_KNOWLEDGE_OCEAN_COLLECTOR_HEALTH_V1",
        "created_at": created,
        "event": event,
        "run_id": str(run_id),
        "run_attempt": str(run_attempt),
        "commit_sha": commit_sha,
        "run_status": run_status,
        "previous_run_id": previous_run_id,
        "previous_successful_run": prior_success,
        "totals": {
            "records_seen": total,
            "new_unique_records_vs_previous_snapshot": new_count,
            "known_unique_fingerprints_in_cache": len(merged_seen),
            "files_seen": len(files),
            "malformed_jsonl_rows": malformed,
        },
        "files": files,
        "training_gate": {
            "training_approved": False,
            "training_started": False,
            "weights_changed": False,
            "note": "Freshness and deduplication are observability signals, not rights, privacy, quality, safety, or training approval."
        },
    }
    (root / "collector-health-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/knowledge-ocean")
    parser.add_argument("--state", default="data/knowledge-ocean/cumulative/collector-health-state.json")
    parser.add_argument("--event", default="unknown")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--run-attempt", default="1")
    parser.add_argument("--commit-sha", default="")
    parser.add_argument("--status", default="success", choices=("success", "failure", "cancelled", "unknown"))
    args = parser.parse_args()
    report = build_collector_health(
        args.root, state_path=args.state, event=args.event, run_id=args.run_id,
        run_attempt=args.run_attempt, commit_sha=args.commit_sha, run_status=args.status,
    )
    print(json.dumps({
        "run_status": report["run_status"],
        "records_seen": report["totals"]["records_seen"],
        "new_unique_records": report["totals"]["new_unique_records_vs_previous_snapshot"],
        "files_seen": report["totals"]["files_seen"],
        "training_approved": False,
        "training_started": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
