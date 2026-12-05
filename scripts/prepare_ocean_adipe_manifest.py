"""Convert a Knowledge Ocean crawl into an ADIPE manifest for human review."""
from __future__ import annotations

import argparse
import json

from aurora.ocean_adipe_bridge import OceanBridgeError, convert_ocean_crawl_to_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crawl-manifest", required=True, help="Knowledge Ocean crawl-manifest.json")
    parser.add_argument("--output-manifest", default="data/multimodal/ocean-manifest.json")
    args = parser.parse_args()
    try:
        report = convert_ocean_crawl_to_manifest(
            args.crawl_manifest, output_manifest_path=args.output_manifest,
        )
    except (OSError, ValueError, OceanBridgeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"status": "manifest_prepared", **report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
