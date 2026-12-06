#!/usr/bin/env python3
"""Audit staged Europe PMC candidates without approving training."""
import argparse, json
from pathlib import Path
from aurora.europe_pmc_candidate_audit import audit_europe_pmc_candidates

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--corpus-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit_europe_pmc_candidates(args.candidates, args.corpus_root)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["records_rejected"] == 0 else 2

if __name__ == "__main__":
    raise SystemExit(main())
