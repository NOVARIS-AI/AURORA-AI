"""Mechanically check source evidence without granting training permission."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from aurora.open_data_policy import assess_open_data_record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSON array of source evidence records")
    parser.add_argument("--output", default="experiments/open-data-evidence-report.json")
    args = parser.parse_args()
    records = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if not isinstance(records, list) or any(not isinstance(x, dict) for x in records):
        parser.error("Input must be a JSON array of source objects.")
    results = [assess_open_data_record(item) for item in records]
    report = {
        "schema_version": 1,
        "pipeline": "aurora_open_data_evidence_check_v1",
        "source_count": len(results),
        "evidence_complete_count": sum(x["status"] == "evidence_complete_external_rights_review_still_required" for x in results),
        "blocked_count": sum(x["status"] == "blocked_pending_evidence" for x in results),
        "training_started": False,
        "training_eligibility_granted": False,
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("source_count", "evidence_complete_count", "blocked_count", "training_started", "training_eligibility_granted",)}, indent=2))
    print(f"Report: {output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
