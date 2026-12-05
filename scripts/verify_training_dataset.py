"""Verify AAIA intake, exact file hashes, and source-isolated dataset splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.multimodal_dataset import MultimodalDatasetError, load_verified_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--staging-root", required=True)
    parser.add_argument("--intake-report", required=True)
    parser.add_argument("--aaia-report", required=True, help="Universal AAIA report used to re-verify exact hashes")
    parser.add_argument("--splits", required=True, help="JSON list or {assignments: [...]} split file")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-artifact-mb", type=int, default=50)
    args = parser.parse_args()
    try:
        samples, split_report = load_verified_dataset(
            manifest_path=args.manifest,
            staging_root=args.staging_root,
            intake_report_path=args.intake_report,
            aaia_report_path=args.aaia_report,
            split_assignments_path=args.splits,
            max_artifact_bytes=args.max_artifact_mb * 1024 * 1024,
        )
    except (OSError, ValueError, MultimodalDatasetError) as exc:
        parser.error(str(exc))
    report = {
        "schema_version": 1,
        "status": "verified_ready_for_modality_adapters",
        "sample_count": len(samples),
        "modality_counts": {},
        "split_report": split_report,
        "training_started": False,
        "weights_changed": False,
        "note": "This confirms approved bytes and split integrity only. It does not decode media or launch training.",
    }
    for sample in samples:
        report["modality_counts"][sample.modality] = report["modality_counts"].get(sample.modality, 0) + 1
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "sample_count", "modality_counts", "training_started")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
