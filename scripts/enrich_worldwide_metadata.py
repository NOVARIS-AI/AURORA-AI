#!/usr/bin/env python3
"""Create auditable normalized metadata enrichment for Knowledge Ocean JSONL."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from aurora.worldwide_metadata_enrichment import enrich_records, load_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--output", default="data/knowledge-ocean/triage/worldwide-metadata-enriched.jsonl")
    parser.add_argument("--report", default="data/knowledge-ocean/triage/worldwide-metadata-enrichment-report.json")
    args = parser.parse_args()
    records, malformed = load_jsonl(args.input_root)
    enriched, report = enrich_records(records)
    report["malformed_rows"] = malformed
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as stream:
        for row in enriched:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    report_path = Path(args.report); report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if malformed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
