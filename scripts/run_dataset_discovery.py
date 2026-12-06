"""Run bounded public dataset discovery and route samples into ADIPE/AAIA review."""
from __future__ import annotations
import argparse, json
from aurora.dataset_discovery import DatasetDiscoveryError, discover_and_prepare_datasets

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="configs/training-resource-catalog.json")
    parser.add_argument("--output-dir", default="data/dataset-discovery")
    parser.add_argument("--search-term", action="append", dest="search_terms")
    parser.add_argument("--max-datasets", type=int, default=4)
    parser.add_argument("--sample-rows", type=int, default=3)
    parser.add_argument("--pause-seconds", type=float, default=0.25)
    args = parser.parse_args()
    try:
        report = discover_and_prepare_datasets(args.catalog, output_dir=args.output_dir,
            search_terms=args.search_terms, max_datasets=args.max_datasets,
            sample_rows_per_dataset=args.sample_rows, request_pause_seconds=args.pause_seconds)
    except (OSError, DatasetDiscoveryError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
