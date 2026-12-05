"""Compare structured claim assessments exported by AI providers."""
from __future__ import annotations

import argparse
import json

from aurora.provider_review import (
    aggregate_assessments,
    read_assessments,
    write_review,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare AI-provider claim reviews without treating consensus as truth."
    )
    parser.add_argument("--input", required=True, help="JSONL file containing provider assessments")
    parser.add_argument("--output", required=True, help="Output JSON report path")
    parser.add_argument("--minimum-providers", type=int, default=2)
    args = parser.parse_args()

    assessments = read_assessments(args.input)
    result = aggregate_assessments(
        assessments, minimum_providers=args.minimum_providers
    )
    write_review(args.output, result)
    print(json.dumps(result["summary"], sort_keys=True))
    print("All claims remain unverified; provider agreement does not establish truth.")


if __name__ == "__main__":
    main()
