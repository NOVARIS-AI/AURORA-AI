"""Run conservative metadata triage on discovered datasets."""
from __future__ import annotations
import argparse
import json
from aurora.candidate_quality import build_candidate_triage


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--filtered-output", required=True)
    args = parser.parse_args()
    report = build_candidate_triage(args.input, args.output, args.filtered_output)
    print(json.dumps({k: report[k] for k in ("candidate_count", "prioritised_for_rights_review", "needs_review", "excluded_from_foundation_pretraining")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
