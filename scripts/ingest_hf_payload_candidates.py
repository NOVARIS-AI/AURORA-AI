"""Stage a bounded set of pinned, permissively screened Hugging Face samples."""
from __future__ import annotations

import argparse
import json
from aurora.hf_payload_ingest import HFPayloadIngestError, ingest_hf_payload_candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery-report", default="reports/huggingface-dataset-discovery.json")
    parser.add_argument("--output-dir", default="data/hf-payload-candidates")
    parser.add_argument("--max-datasets", type=int, default=12)
    parser.add_argument("--rows-per-dataset", type=int, default=8)
    parser.add_argument("--source-timeout-seconds", type=int, default=30)
    args = parser.parse_args()
    try:
        report = ingest_hf_payload_candidates(
            args.discovery_report, output_dir=args.output_dir,
            max_datasets=args.max_datasets, rows_per_dataset=args.rows_per_dataset,
            source_timeout_seconds=args.source_timeout_seconds,
        )
    except (OSError, ValueError, HFPayloadIngestError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "datasets_attempted": report["datasets_attempted"],
        "datasets_staged": report["datasets_staged"],
        "samples_staged": report["samples_staged"],
        "training_approved": report["training_approved"],
        "training_started": report["training_started"],
        "manifest": report["files"]["manifest"],
        "outcomes": report["outcomes"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
