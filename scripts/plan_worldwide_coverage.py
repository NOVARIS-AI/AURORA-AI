#!/usr/bin/env python3
"""Generate AURORA's all-region source coverage plan; performs no fetching."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from aurora.global_knowledge_discovery import load_global_catalog
from aurora.worldwide_coverage import build_worldwide_coverage_plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="configs/global-knowledge-discovery.json")
    parser.add_argument("--output", default="data/knowledge-ocean/triage/worldwide-coverage-plan.json")
    args = parser.parse_args()
    plan = build_worldwide_coverage_plan(load_global_catalog(args.catalog))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in plan.items() if key != "regions"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
