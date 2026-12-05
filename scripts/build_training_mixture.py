"""Prepare a deterministic, rights-gated AURORA training corpus."""
import argparse
import json

from aurora.dataset_mixture import DatasetMixtureError, build_training_mixture


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="data/manifest.jsonl")
    parser.add_argument("--train-manifest", default="data/curated/train.manifest.jsonl")
    parser.add_argument("--quality-report", default="data/curated/train-quality.json")
    parser.add_argument("--review-ledger", default="data/review-ledger.jsonl")
    parser.add_argument("--config", required=True, help="JSON mixture weights and optional target_documents/seed")
    parser.add_argument("--output-dir", default="data/training-mixture")
    args = parser.parse_args()
    try:
        report = build_training_mixture(
            args.registry, args.train_manifest, args.quality_report,
            args.review_ledger, args.config, args.output_dir,
        )
    except (DatasetMixtureError, OSError, ValueError) as exc:
        raise SystemExit(f"Training mixture blocked: {exc}") from exc
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
