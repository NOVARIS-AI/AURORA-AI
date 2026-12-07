"""Assess the latest scheduled Knowledge Ocean workflow run."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def assess_scheduled_runs(
    runs: list[dict[str, Any]],
    *,
    now: datetime | None = None,
    max_age_hours: float = 8.0,
) -> dict[str, Any]:
    if max_age_hours <= 0:
        raise ValueError("max_age_hours must be positive")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    scheduled = [r for r in runs if r.get("event") == "schedule"]
    scheduled.sort(key=lambda r: str(r.get("created_at") or ""), reverse=True)
    if not scheduled:
        return {
            "status": "missing",
            "healthy": False,
            "reason": "No scheduled Knowledge Ocean workflow run is visible.",
            "latest_run": None,
        }
    latest = scheduled[0]
    raw_time = latest.get("created_at")
    try:
        created = datetime.fromisoformat(str(raw_time).replace("Z", "+00:00"))
        if created.tzinfo is None:
            raise ValueError
    except (TypeError, ValueError):
        return {
            "status": "invalid_timestamp",
            "healthy": False,
            "reason": "Latest scheduled run has no valid timezone-aware created_at timestamp.",
            "latest_run": latest,
        }
    age_hours = max(0.0, (now - created).total_seconds() / 3600)
    state = latest.get("status")
    conclusion = latest.get("conclusion")
    if age_hours > max_age_hours:
        status, healthy = "stale", False
        reason = f"Latest scheduled run is {age_hours:.1f} hours old; threshold is {max_age_hours:.1f} hours."
    elif state in {"queued", "in_progress"}:
        status, healthy = "running", True
        reason = "Latest scheduled run is queued or in progress within the freshness window."
    elif state == "completed" and conclusion == "success":
        status, healthy = "success", True
        reason = "Latest scheduled run completed successfully within the freshness window."
    else:
        status, healthy = "failed", False
        reason = f"Latest scheduled run ended as status={state!r}, conclusion={conclusion!r}."
    return {
        "status": status,
        "healthy": healthy,
        "reason": reason,
        "age_hours": round(age_hours, 2),
        "max_age_hours": max_age_hours,
        "latest_run": {
            "id": latest.get("id"),
            "created_at": raw_time,
            "updated_at": latest.get("updated_at"),
            "status": state,
            "conclusion": conclusion,
            "html_url": latest.get("html_url"),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-json", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-age-hours", type=float, default=8.0)
    args = parser.parse_args()
    payload = json.loads(Path(args.runs_json).read_text(encoding="utf-8"))
    runs = payload.get("workflow_runs", []) if isinstance(payload, dict) else []
    report = assess_scheduled_runs(runs, max_age_hours=args.max_age_hours)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
