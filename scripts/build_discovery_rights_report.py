"""Build a fail-closed rights evidence report from bounded dataset discovery."""
from __future__ import annotations

import argparse
import json

from aurora.discovery_rights_bridge import (
    DiscoveryRightsBridgeError,
    build_discovery_rights_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery", required=True, help="dataset-discovery.json from bounded discovery")
    parser.add_argument("--output", default="data/dataset-discovery/open-data-eligibility.json")
    parser.add_argument("--evidence", help="Optional JSON evidence object keyed by exact dataset_id")
    args = parser.parse_args()
    try:
        report = build_discovery_rights_report(
            args.discovery, output_path=args.output, evidence_path=args.evidence
        )
    except (OSError, DiscoveryRightsBridgeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "datasets_assessed": report["dataset_count"],
        "status_counts": report["status_counts"],
        "training_eligibility_granted": False,
        "training_started": False,
        "report": args.output,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
