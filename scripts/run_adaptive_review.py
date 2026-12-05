"""Run AURORA's adaptive research review on a JSON evaluation file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.adaptive_engine import run_adaptive_review


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", required=True, help="JSON file containing a list of {capability, success} records.")
    parser.add_argument("--output", required=True, help="Output JSON report path.")
    parser.add_argument("--minimum-observations", type=int, default=1)
    parser.add_argument("--failure-threshold", type=float, default=0.5)
    args = parser.parse_args()

    records = json.loads(Path(args.evaluations).read_text(encoding="utf-8"))
    if not isinstance(records, list):
        parser.error("evaluations file must contain a JSON list.")
    report = run_adaptive_review(
        records,
        minimum_observations=args.minimum_observations,
        failure_threshold=args.failure_threshold,
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "review_report_created",
        "capability_gaps": len(report["observed_capability_gaps"]),
        "improvement_proposals": len(report["improvement_proposals"]),
        "output": str(destination),
        "automatic_training": False,
        "automatic_code_modification": False,
    }, indent=2))


if __name__ == "__main__":
    main()
