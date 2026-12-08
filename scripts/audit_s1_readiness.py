"""Run the AURORA S1 source/corpus/tokenizer readiness audit."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from aurora.s1_readiness import audit_s1_readiness

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="configs/aurora-s1-master-dataset-registry.json")
    parser.add_argument("--staged-manifest", default=None)
    parser.add_argument("--staged-root", default=None)
    parser.add_argument("--review-ledger", default=None)
    parser.add_argument("--report", default="reports/s1-readiness.json")
    parser.add_argument("--allow-blocked", action="store_true")
    args = parser.parse_args()
    report = audit_s1_readiness(args.registry, args.staged_manifest, args.staged_root, args.review_ledger)
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "sample_count": report["staged_corpus"]["sample_count"],
                      "blockers": report["blockers"], "report": str(destination)}, indent=2))
    return 0 if args.allow_blocked or report["status"] != "blocked" else 2

if __name__ == "__main__":
    raise SystemExit(main())
