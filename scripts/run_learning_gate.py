"""Run the AAIA universal learning intake gate on candidate metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.learning_gate import LearningGateError, build_learning_gate_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSON object containing a candidates array.")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("candidates"), list):
            parser.error("input JSON must contain a top-level candidates array.")
        report = build_learning_gate_report(payload["candidates"])
    except (OSError, json.JSONDecodeError, LearningGateError) as exc:
        parser.error(str(exc))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "gate_report_created",
        "candidates": report["candidate_count"],
        "approved": report["approved_count"],
        "blocked": report["blocked_count"],
        "output": str(destination),
        "training_started": False,
        "weights_changed": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
