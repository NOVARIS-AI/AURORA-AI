"""Generate a pending source review ledger; never authorizes training."""
from __future__ import annotations

import argparse
import json

from aurora.source_review_ledger import create_source_review_ledger


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default="source-review-ledger.json")
    args = parser.parse_args()
    ledger = create_source_review_ledger(args.manifest, args.output)
    print(json.dumps({
        "status": ledger["status"],
        "source_count": ledger["source_count"],
        "sample_count": ledger["sample_count"],
        "output": args.output,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
