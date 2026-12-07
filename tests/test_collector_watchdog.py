from datetime import datetime, timezone

from aurora.collector_watchdog import assess_scheduled_runs


NOW = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)


def _run(created="2026-12-07T08:17:00Z", status="completed", conclusion="success", event="schedule"):
    return {
        "id": 42, "event": event, "created_at": created, "updated_at": created,
        "status": status, "conclusion": conclusion, "html_url": "https://example.test/run/42",
    }


def test_watchdog_accepts_recent_success():
    result = assess_scheduled_runs([_run()], now=NOW)
    assert result["healthy"] is True
    assert result["status"] == "success"


def test_watchdog_flags_cancelled_scheduled_run():
    result = assess_scheduled_runs([_run(status="completed", conclusion="cancelled")], now=NOW)
    assert result["healthy"] is False
    assert result["status"] == "failed"


def test_watchdog_flags_stale_schedule():
    result = assess_scheduled_runs([_run(created="2026-12-06T00:00:00Z")], now=NOW)
    assert result["healthy"] is False
    assert result["status"] == "stale"


def test_watchdog_ignores_push_runs_and_accepts_running_schedule():
    result = assess_scheduled_runs([
        _run(created="2026-12-07T11:00:00Z", status="in_progress", conclusion=None),
        _run(created="2026-12-07T11:50:00Z", event="push"),
    ], now=NOW)
    assert result["healthy"] is True
    assert result["status"] == "running"


def test_watchdog_reports_missing_schedule():
    result = assess_scheduled_runs([_run(event="push")], now=NOW)
    assert result["healthy"] is False
    assert result["status"] == "missing"
