"""Validate an AURORA text corpus without creating a model or updating weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.text_corpus_preflight import validate_text_corpus


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--corpus-root", required=True)
    parser.add_argument("--rights-report", required=True)
    parser.add_argument("--output", default="corpus-preflight-report.json")
    args = parser.parse_args()
    try:
        report = validate_text_corpus(
            manifest_path=args.manifest,
            corpus_root=args.corpus_root,
            rights_report_path=args.rights_report,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
