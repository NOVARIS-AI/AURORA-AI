"""Run bounded, read-only Hugging Face model metadata discovery."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.hf_hub_discovery import discover_models, write_discovery_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/aurora-hf-model-discovery.json")
    parser.add_argument("--output", default="reports/huggingface-model-discovery.json")
    args = parser.parse_args()
    report = discover_models(args.config)
    write_discovery_report(report, args.output)
    print(json.dumps({
        "report": str(Path(args.output)),
        "candidate_count": report["candidate_count"],
        "query_count": report["query_count"],
        "errors": report["errors"],
        "execution_and_approval": report["execution_and_approval"],
    }, indent=2))
    return 0 if not report["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
