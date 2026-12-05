"""Verify a multimodal staging manifest and exact-hash AAIA receipts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.multimodal_intake import MultimodalIntakeError, prepare_multimodal_batch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON manifest containing records")
    parser.add_argument("--staging-root", required=True, help="Root directory for relative artifact_ref paths")
    parser.add_argument("--aaia-report", required=True, help="Universal AAIA report JSON")
    parser.add_argument("--output", required=True, help="Output intake report JSON")
    parser.add_argument("--max-artifact-mb", type=int, default=50)
    args = parser.parse_args()
    try:
        report = prepare_multimodal_batch(
            args.manifest,
            staging_root=args.staging_root,
            aaia_report_path=args.aaia_report,
            max_artifact_bytes=args.max_artifact_mb * 1024 * 1024,
        )
    except (OSError, ValueError, MultimodalIntakeError) as exc:
        parser.error(str(exc))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "intake_report_created",
        "samples": report["sample_count"],
        "approved_staged": report["approved_staged_count"],
        "blocked": report["blocked_count"],
        "training_started": False,
        "output": str(output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
