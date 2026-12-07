"""Validate and report AURORA's non-corpus Hugging Face capabilities."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.huggingface_ecosystem import build_huggingface_ecosystem_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="configs/aurora-huggingface-ecosystem.json")
    parser.add_argument("--output", default="reports/huggingface-ecosystem-report.json")
    args = parser.parse_args()
    report = build_huggingface_ecosystem_report(args.catalog)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps({
        "status": "valid",
        "capability_count": report["capability_count"],
        "remote_jobs_launched": report["safety_and_execution"]["remote_jobs_launched"],
        "training_authorized": report["safety_and_execution"]["training_authorized"],
        "output": str(destination),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
