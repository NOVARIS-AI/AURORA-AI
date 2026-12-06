"""Build a provenance-preserving, non-training text candidate pack."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.text_candidate_pack import build_text_candidate_pack


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="Explicit JSONL source file; repeat for additional text sources.")
    parser.add_argument("--output-dir", default="data/text-candidate-pack")
    args = parser.parse_args()
    report = build_text_candidate_pack(args.input, args.output_dir)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
