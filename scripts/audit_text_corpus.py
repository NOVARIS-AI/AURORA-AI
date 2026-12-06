#!/usr/bin/env python3
"""Audit exact corpus bytes, source diversity, split coverage and context lengths."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from aurora.corpus_quality import audit_text_corpus

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--corpus-root", required=True)
    parser.add_argument("--context-bytes", type=int, default=512)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = audit_text_corpus(args.manifest, args.corpus_root, context_bytes=args.context_bytes)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["invalid_samples"] == 0 and report["invalid_metadata_sidecars"] == 0 else 2

if __name__ == "__main__":
    raise SystemExit(main())
