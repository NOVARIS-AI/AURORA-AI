"""Audit staged frontier records without approving or preparing training data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.frontier_readiness_audit import audit_frontier_training_readiness


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--staged-root", required=True)
    parser.add_argument("--context-bytes", type=int, default=4096)
    parser.add_argument("--report", default="frontier-training-readiness.json")
    parser.add_argument("--allow-blocked", action="store_true",
                        help="Write the report and exit successfully even when data is not training-ready.")
    args = parser.parse_args()
    report = audit_frontier_training_readiness(
        args.manifest, args.staged_root, context_bytes=args.context_bytes,
    )
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if args.allow_blocked or report["status"] != "blocked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
