"""Audit staged Hub payloads and all 20 AURORA modality lanes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from aurora.multimodal_readiness import MultimodalReadinessError, audit_multimodal_readiness


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/hf-payload-candidates/manifest.json")
    parser.add_argument("--staging-root", default="data/hf-payload-candidates/staging")
    parser.add_argument("--discovery-report", default="reports/huggingface-dataset-discovery.json")
    parser.add_argument("--output", default="reports/multimodal-readiness.json")
    args = parser.parse_args()
    try:
        report = audit_multimodal_readiness(args.manifest, args.staging_root, args.discovery_report)
    except (OSError, ValueError, MultimodalReadinessError) as exc:
        parser.error(str(exc))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidate_samples": report["candidate_samples"],
        "verified_payload_samples": report["verified_payload_samples"],
        "modality_counts": report["modality_counts"],
        "training_ready": report["training_ready"],
        "report": str(output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
