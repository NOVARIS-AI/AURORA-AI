import json
from datetime import datetime, timezone
from pathlib import Path

from aurora.collector_health import build_collector_health


def _write(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_collector_health_counts_new_records_and_remembers_success(tmp_path):
    root = tmp_path / "ocean"
    state = tmp_path / "state.json"
    _write(root / "wikipedia" / "records.jsonl", [
        {"source_id": "wiki:1", "content": "one"},
        {"source_id": "wiki:2", "content": "two"},
    ])
    first = build_collector_health(
        root, state_path=state, event="schedule", run_id="100",
        now=datetime(2026, 12, 7, tzinfo=timezone.utc),
    )
    assert first["totals"]["records_seen"] == 2
    assert first["totals"]["new_unique_records_vs_previous_snapshot"] == 2
    assert first["training_gate"]["training_approved"] is False

    _write(root / "wikipedia" / "records.jsonl", [
        {"source_id": "wiki:1", "content": "one"},
        {"source_id": "wiki:2", "content": "two"},
        {"source_id": "wiki:3", "content": "three"},
    ])
    second = build_collector_health(
        root, state_path=state, event="schedule", run_id="101",
        now=datetime(2026, 12, 7, 4, tzinfo=timezone.utc),
    )
    assert second["totals"]["new_unique_records_vs_previous_snapshot"] == 1
    assert second["previous_successful_run"]["run_id"] == "100"


def test_failed_run_does_not_replace_last_successful_marker(tmp_path):
    root = tmp_path / "ocean"
    state = tmp_path / "state.json"
    _write(root / "records.jsonl", [{"source_id": "a"}])
    build_collector_health(root, state_path=state, run_id="ok", run_status="success")
    failed = build_collector_health(root, state_path=state, run_id="bad", run_status="failure")
    assert failed["previous_successful_run"]["run_id"] == "ok"
    stored = json.loads(state.read_text(encoding="utf-8"))
    assert stored["last_successful_run"]["run_id"] == "ok"
    assert stored["last_run_status"] == "failure"


def test_malformed_rows_are_reported_and_history_is_not_counted(tmp_path):
    root = tmp_path / "ocean"
    state = tmp_path / "state.json"
    (root / "source.jsonl").parent.mkdir(parents=True)
    (root / "source.jsonl").write_text('{"source_id":"a"}\nnot-json\n', encoding="utf-8")
    report = build_collector_health(root, state_path=state)
    assert report["totals"]["records_seen"] == 1
    assert report["totals"]["malformed_jsonl_rows"] == 1
    assert report["totals"]["files_seen"] == 1


def test_changed_payload_under_same_source_identifier_is_detected(tmp_path):
    root = tmp_path / "ocean"
    state = tmp_path / "state.json"
    _write(root / "records.jsonl", [{"source_id": "same-id", "content": "version one"}])
    build_collector_health(root, state_path=state)
    _write(root / "records.jsonl", [{"source_id": "same-id", "content": "version two"}])
    report = build_collector_health(root, state_path=state)
    assert report["totals"]["new_unique_records_vs_previous_snapshot"] == 1
