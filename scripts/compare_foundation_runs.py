"""Compare two Foundation Track runs in bits per byte of the same held-out text.

Reads two run-report JSON files; performs no model execution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.foundation_comparison import (
    DEFAULT_TOLERANCE,
    MATCH_CRITERIA,
    compare_runs,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-a", required=True, help="run report JSON, e.g. the byte-v1 baseline")
    parser.add_argument("--run-b", required=True, help="run report JSON, e.g. the modern candidate")
    parser.add_argument("--matched-on", choices=MATCH_CRITERIA, default="compute")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--output", default="reports/foundation-run-comparison.json")
    args = parser.parse_args()
    runs = [json.loads(Path(path).read_text(encoding="utf-8")) for path in (args.run_a, args.run_b)]
    report = compare_runs(runs[0], runs[1], matched_on=args.matched_on, tolerance=args.tolerance)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    a, b = report["runs"]["a"], report["runs"]["b"]
    print(f"{a['label']}: {a['bits_per_byte']:.4f} bits/byte; {b['label']}: {b['bits_per_byte']:.4f} bits/byte")
    print(f"Matched on {report['matched_on']}: {report['matched']}; valid comparison: {report['valid_comparison']}")
    for warning in report["warnings"]:
        print(f"Warning: {warning}")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
