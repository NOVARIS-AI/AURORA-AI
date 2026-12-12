#!/usr/bin/env python3
"""Run the Practical Track conversation-quality triage audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.practical_quality import audit_practical_quality


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--near-duplicate-limit", type=int, default=2000)
    args = parser.parse_args()
    try:
        report = audit_practical_quality(
            args.data_dir, near_duplicate_limit=args.near_duplicate_limit
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Practical quality audit blocked: {exc}") from exc
    output = args.output or args.data_dir / "practical_quality_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "total_examples": report["total_examples"],
        "issue_counts": report["issue_counts"],
        "cross_split_exact_prompt_duplicates": len(report["cross_split_exact_prompt_duplicates"]),
        "output": str(output),
        "training_authorized": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
