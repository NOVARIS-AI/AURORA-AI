"""Preflight or explicitly launch a source-isolated AAIA-approved multimodal experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.multimodal_experiment import MultimodalExperimentError, run_multimodal_experiment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--staging-root", required=True)
    parser.add_argument("--intake-report", required=True)
    parser.add_argument("--aaia-report", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--launch", action="store_true", help="Actually change model weights; omitted means preflight only.")
    parser.add_argument("--rights-report", help="Externally supplied exact-sample model-training rights clearance; required with --launch.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    try:
        report = run_multimodal_experiment(
            manifest_path=args.manifest,
            staging_root=args.staging_root,
            intake_report_path=args.intake_report,
            aaia_report_path=args.aaia_report,
            split_assignments_path=args.splits,
            output_dir=args.output_dir,
            launch=args.launch,
            epochs=args.epochs,
            patience=args.patience,
            block_size=args.block_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            learning_rate=args.learning_rate,
            seed=args.seed,
            device_name=args.device,
            rights_report_path=args.rights_report,
        )
    except (OSError, ValueError, MultimodalExperimentError) as exc:
        parser.error(str(exc))
    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    report_path = destination / "aurora-multimodal-experiment.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "sample_count": report["sample_count"],
        "modality_counts": report["modality_counts"],
        "training_started": report["training_started"],
        "report": str(report_path),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
