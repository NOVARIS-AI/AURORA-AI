#!/usr/bin/env python3
"""Build an observational inventory of AURORA's staged text Knowledge Ocean."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from aurora.text_ocean_inventory import build_text_ocean_inventory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/knowledge-ocean")
    parser.add_argument("--output", default="data/knowledge-ocean/triage/text-ocean-inventory.json")
    args = parser.parse_args()
    report = build_text_ocean_inventory(args.root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "records_seen": report["totals"]["records_seen"],
        "unique_source_ids": report["unique_source_ids"],
        "providers": report["providers"],
        "training_approved": False,
        "training_started": False,
    }, indent=2))
    return 0 if report["status"] == "inventory_completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
