"""Run AURORA's heuristic dataset quality and classification stage."""
from __future__ import annotations

import argparse
import json

from aurora.dataset_quality import analyse_curated_manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyse a curated JSONL manifest; does not approve training data."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        report = analyse_curated_manifest(args.manifest, args.output)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Dataset analysis blocked: {exc}") from exc
    print(json.dumps({
        "status": "analysis_completed_not_training_approved",
        "document_count": report["document_count"],
        "language_candidate_counts": report["language_candidate_counts"],
        "quality_flag_counts": report["quality_flag_counts"],
        "documents_needing_review": report["documents_needing_review"],
        "output": args.output,
        "training_eligibility": "not granted",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
