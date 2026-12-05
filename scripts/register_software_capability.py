"""Stage a software capability after exact-hash AAIA and test-report approval."""
from __future__ import annotations

import argparse
import json

from aurora.software_registry import SoftwareRegistryError, register_software_capability


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--test-report", required=True)
    parser.add_argument("--aaia-gate-report", required=True)
    parser.add_argument("--registry", default="software/registry.jsonl")
    parser.add_argument("--capability-id", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--description", required=True)
    parser.add_argument("--kind", choices=("software_capability", "tool_trace"), default="software_capability")
    args = parser.parse_args()
    try:
        record = register_software_capability(
            args.artifact, args.test_report, args.aaia_gate_report, args.registry,
            capability_id=args.capability_id, version=args.version,
            description=args.description, kind=args.kind,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "status": record["status"],
        "capability_id": record["capability_id"],
        "artifact_sha256": record["artifact_sha256"],
        "test_report_sha256": record["test_report_sha256"],
        "execution_or_installation_performed": False,
        "permissions_granted": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
