"""Materialize explicitly approved, allowlisted media references from a corpus manifest."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from aurora.media_materialization import materialize_media


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--host-allowlist", required=True, help="JSON mapping dataset IDs to exact HTTPS hostnames")
    parser.add_argument("--max-asset-bytes", type=int, default=25 * 1024 * 1024)
    parser.add_argument("--max-total-bytes", type=int, default=250 * 1024 * 1024)
    args = parser.parse_args()
    allowlist = json.loads(Path(args.host_allowlist).read_text(encoding="utf-8"))
    if not isinstance(allowlist, dict):
        parser.error("host allowlist must be a JSON object")
    report = materialize_media(
        args.manifest, args.output_dir, host_allowlist=allowlist,
        max_asset_bytes=args.max_asset_bytes, max_total_bytes=args.max_total_bytes,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
