#!/usr/bin/env python3
"""Generate AURORA's worldwide source and observed-coverage report."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from aurora.global_knowledge_discovery import load_global_catalog
from aurora.worldwide_coverage import build_worldwide_coverage_plan, load_observed_records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="configs/global-knowledge-discovery.json")
    parser.add_argument("--inventory-root", help="Optional Knowledge Ocean root containing JSONL records")
    parser.add_argument("--output", default="data/knowledge-ocean/triage/worldwide-coverage-plan.json")
    args = parser.parse_args()
    records, scan = load_observed_records(args.inventory_root) if args.inventory_root else ([], {"files_seen": 0, "records_seen": 0, "malformed_rows": 0})
    plan = build_worldwide_coverage_plan(load_global_catalog(args.catalog), records)
    plan["inventory_scan"] = scan
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "plan_type": plan["plan_type"],
        "regions_in_scope": plan["regions_in_scope"],
        "observed_corpus": plan["observed_corpus"],
        "inventory_scan": scan,
        "training_approved": False,
        "training_started": False,
    }, indent=2))
    return 0 if scan["malformed_rows"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
