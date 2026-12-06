"""Validate the AURORA resource catalogue and build a local discovery registry."""
from __future__ import annotations

import argparse
import json

from aurora.resource_registry import ResourceRegistryError, build_resource_registry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", default="configs/training-resource-catalog.json")
    parser.add_argument("--output", default="data/resource-registry/registry.json")
    args = parser.parse_args()
    try:
        report = build_resource_registry(args.catalog, args.output)
    except (OSError, ResourceRegistryError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "status": "catalogue_validated",
        "resources": report["resource_count"],
        "output": args.output,
        "training_approved": 0,
        "training_started": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
