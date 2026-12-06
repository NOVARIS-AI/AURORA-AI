"""Check exact-sample rights receipts before AURORA training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.multimodal_dataset import load_verified_dataset
from aurora.training_rights_gate import TrainingRightsGateError, verify_training_rights


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--staging-root", required=True)
    parser.add_argument("--intake-report", required=True)
    parser.add_argument("--aaia-report", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--rights-report", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        samples, _ = load_verified_dataset(
            manifest_path=args.manifest,
            staging_root=args.staging_root,
            intake_report_path=args.intake_report,
            aaia_report_path=args.aaia_report,
            split_assignments_path=args.splits,
        )
        report = verify_training_rights(samples, args.rights_report)
    except (OSError, ValueError, TrainingRightsGateError) as exc:
        parser.error(str(exc))
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
