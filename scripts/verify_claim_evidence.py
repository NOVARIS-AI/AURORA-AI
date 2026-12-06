"""Build AURORA's attributed claim-evidence report."""
from __future__ import annotations

import argparse
import json

from aurora.claim_verification import (
    build_claim_verification_report,
    read_claim_records,
    write_claim_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare evidence for claims without asserting truth.")
    parser.add_argument("--input", required=True, help="JSON file containing a claims array")
    parser.add_argument("--output", required=True, help="Output evidence report JSON")
    parser.add_argument("--minimum-independent-sources", type=int, default=2)
    args = parser.parse_args()
    report = build_claim_verification_report(
        read_claim_records(args.input),
        minimum_independent_sources=args.minimum_independent_sources,
    )
    write_claim_report(args.output, report)
    print(json.dumps({
        "claim_count": report["claim_count"],
        "status_counts": report["status_counts"],
        "all_claims_unverified": report["all_claims_unverified"],
        "training_eligibility": report["training_eligibility"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
