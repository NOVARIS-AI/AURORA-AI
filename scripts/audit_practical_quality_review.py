#!/usr/bin/env python3
"""Validate the Practical Track human quality-review record."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.practical_quality_review import validate_quality_review


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = validate_quality_review(args.data_dir, args.report, args.review)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Practical quality review blocked: {exc}") from exc
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["review_status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
