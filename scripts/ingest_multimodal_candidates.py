"""Fetch bounded public structured rows from multimodal dataset candidates."""
from __future__ import annotations
import argparse
import json
from aurora.hf_multimodal_ingest import MultimodalSourceIngestError, ingest_multimodal_dataset_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--output-dir", default="data/multimodal-candidates")
    parser.add_argument("--max-datasets", type=int, default=12)
    parser.add_argument("--rows-per-dataset", type=int, default=2)
    args = parser.parse_args()
    try:
        report = ingest_multimodal_dataset_rows(
            args.candidates, output_dir=args.output_dir,
            max_datasets=args.max_datasets, rows_per_dataset=args.rows_per_dataset,
        )
    except (OSError, ValueError, MultimodalSourceIngestError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "datasets_inspected": report["datasets_inspected"],
        "samples_staged": report["samples_staged"],
        "samples_quarantined": report["samples_quarantined"],
        "manifest": report["files"]["manifest"],
        "training_approved": False,
        "training_started": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
