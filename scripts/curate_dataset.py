"""Run AURORA's provenance-preserving local dataset curation stage."""
from __future__ import annotations

import argparse
import json

from aurora.dataset_curation import DatasetCurationError, curate_registered_datasets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Curate registered local text datasets without granting rights approval."
    )
    parser.add_argument("--registry", default="data/manifest.jsonl")
    parser.add_argument("--output-dir", default="data/curated")
    parser.add_argument(
        "--splits",
        default="train,validation,test",
        help="Comma-separated registered splits (train,validation,test).",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    splits = tuple(part.strip().lower() for part in args.splits.split(",") if part.strip())
    try:
        report = curate_registered_datasets(
            args.registry, args.output_dir, splits=splits
        )
    except (DatasetCurationError, OSError, ValueError) as exc:
        raise SystemExit(f"Dataset curation blocked: {exc}") from exc

    print(json.dumps({
        "status": "curation_completed_not_training_approved",
        "source_count": report["summary"]["source_count"],
        "unique_document_count": report["summary"]["unique_document_count"],
        "exact_duplicate_document_count": report["summary"]["exact_duplicate_document_count"],
        "splits": report["splits"],
        "report_file": report["report_file"],
        "rights_clearance": "still requires human review",
        "training_eligibility": "not granted",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
