"""Validate and summarize the AURORA S1 master source registry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.s1_registry import validate_s1_registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="configs/aurora-s1-master-dataset-registry.json")
    parser.add_argument("--report", default=None)
    args = parser.parse_args()
    registry = json.loads(Path(args.registry).read_text(encoding="utf-8"))
    report = validate_s1_registry(registry)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
