#!/usr/bin/env python3
"""Stage rights-matched Europe PMC article text for external review; never train."""
from __future__ import annotations
import argparse
import json
from aurora.europe_pmc_fulltext import ingest_europe_pmc_fulltext


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, help="Europe PMC metadata JSONL from the text Knowledge Ocean")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-articles", type=int, default=50)
    parser.add_argument("--pause-seconds", type=float, default=0.5)
    args = parser.parse_args()
    report = ingest_europe_pmc_fulltext(
        args.metadata, args.output_dir,
        max_articles=args.max_articles, pause_seconds=args.pause_seconds,
    )
    print(json.dumps({k:v for k,v in report.items() if k != "rejections"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
