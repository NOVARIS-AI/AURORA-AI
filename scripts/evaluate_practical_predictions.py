#!/usr/bin/env python3
"""Score Practical Track predictions against a fixed evaluation task file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.practical_evaluation import evaluate_practical_predictions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = evaluate_practical_predictions(args.tasks, args.predictions)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Practical evaluation blocked: {exc}") from exc
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "overall": report["overall"],
        "by_skill": report["by_skill"],
        "by_category": report["by_category"],
        "output": str(args.output),
        "training_authorized": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
