"""Audit a curated dataset and create an unapproved AAIA candidate pack for automated checks."""
from __future__ import annotations

import argparse
import json

from aurora.data_intelligence import DataIntelligenceError, prepare_data_intelligence_batch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Curated JSON manifest with a records array")
    parser.add_argument("--staging-root", required=True, help="Directory containing staged artifact files")
    parser.add_argument("--review-pack", default="data/multimodal/aaia-candidates.json")
    parser.add_argument("--report", default="data/multimodal/data-intelligence-report.json")
    parser.add_argument("--max-artifact-mb", type=int, default=50)
    args = parser.parse_args()
    try:
        report = prepare_data_intelligence_batch(
            args.manifest, staging_root=args.staging_root,
            review_pack_path=args.review_pack, report_path=args.report,
            max_artifact_bytes=args.max_artifact_mb * 1024 * 1024,
        )
    except (OSError, ValueError, DataIntelligenceError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "status": "automated_candidate_pack_created", "verified_unique": report["verified_unique_count"],
        "duplicates": report["duplicate_count"], "blocked": report["blocked_count"],
        "aaia_candidates": report["review_pack_candidate_count"],
        "approval_status": report["approval_status"], "training_started": report["training_started"],
        "report": args.report, "review_pack": args.review_pack,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
