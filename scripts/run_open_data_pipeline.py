"""Run bounded open dataset discovery and a fail-closed evidence assessment."""
from __future__ import annotations

import argparse
import json

from aurora.open_data_pipeline import OpenDataPipelineError, run_open_data_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery-catalog", default="configs/training-resource-catalog.json")
    parser.add_argument("--policy-catalog", default="configs/open-data-source-catalog.json")
    parser.add_argument("--output-dir", default="data/open-data-pipeline")
    parser.add_argument("--search-term", action="append", dest="search_terms")
    parser.add_argument("--max-datasets", type=int, default=3)
    parser.add_argument("--sample-rows", type=int, default=1)
    args = parser.parse_args()
    try:
        result = run_open_data_pipeline(
            args.discovery_catalog, args.policy_catalog, args.output_dir,
            search_terms=args.search_terms, max_datasets=args.max_datasets,
            sample_rows_per_dataset=args.sample_rows,
        )
    except (OSError, ValueError, OpenDataPipelineError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
