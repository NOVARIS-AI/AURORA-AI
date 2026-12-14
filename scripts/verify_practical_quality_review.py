#!/usr/bin/env python3
"""Verify a human review of the exact Practical Track quality report and corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.practical_review import verify_quality_review


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = verify_quality_review(args.data_dir)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Practical quality review blocked: {exc}") from exc
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
