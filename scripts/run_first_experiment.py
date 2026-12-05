"""Preflight and, with explicit opt-in, launch AURORA's first foundation run."""
import argparse
import json
from pathlib import Path

from aurora.first_experiment import (
    FirstExperimentError,
    launch_first_experiment,
    prepare_first_experiment,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixture-report", default="data/training-mixture/mixture-report.json")
    parser.add_argument("--registry", default="data/manifest.jsonl")
    parser.add_argument("--review-ledger", default="data/review-ledger.jsonl")
    parser.add_argument("--config", default="configs/tiny.json")
    parser.add_argument("--test-data", help="Independent held-out test corpus; required with --launch")
    parser.add_argument("--aaia-gate-report", help="AAIA report approving the exact training mixture; required with --launch")
    parser.add_argument("--output", default="experiments/first-training-readiness.json")
    parser.add_argument("--launch", action="store_true", help="Actually train and then evaluate; otherwise only preflight")
    parser.add_argument("--steps", type=int, help="Optional training-step override")
    parser.add_argument("--checkpoint", default="checkpoints/aurora-first-foundation.pt")
    parser.add_argument("--experiment", default="experiments/first-foundation.json")
    args = parser.parse_args()

    if args.launch and not args.test_data:
        parser.error("--test-data is required with --launch so the run has an independent final evaluation.")
    if args.launch and not args.aaia_gate_report:
        parser.error("--aaia-gate-report is required with --launch so the exact training mixture passes AAIA.")

    try:
        readiness = prepare_first_experiment(
            args.mixture_report,
            args.registry,
            args.review_ledger,
            args.config,
            test_data_path=args.test_data,
        )
    except (FirstExperimentError, OSError, ValueError) as exc:
        parser.error(str(exc))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(readiness, indent=2) + "\n", encoding="utf-8")
    print(f"Readiness status: {readiness['status']}")
    print(f"Verified sources: {readiness['verified_source_count']}")
    print(f"Verified documents: {readiness['verified_document_count']}")
    print(f"Training corpus SHA-256: {readiness['training_data_sha256']}")
    print(f"Saved readiness report: {output}")

    if not args.launch:
        print("Preflight only. No model weights were changed.")
        print("Add --launch and an independent --test-data file only when ready to run.")
        return 0

    try:
        result = launch_first_experiment(
            readiness,
            config_path=args.config,
            test_data_path=args.test_data,
            checkpoint_path=args.checkpoint,
            experiment_path=args.experiment,
            aaia_gate_report_path=args.aaia_gate_report,
            steps=args.steps,
        )
    except (FirstExperimentError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
