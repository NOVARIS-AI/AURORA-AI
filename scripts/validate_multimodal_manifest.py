#!/usr/bin/env python3
"""Validate an AURORA multimodal training manifest without launching training."""
from __future__ import annotations

import argparse
import json
import sys

from aurora.multimodal_contracts import MultimodalManifestError, validate_multimodal_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--payload-root", required=True)
    parser.add_argument("--metadata-only", action="store_true",
                        help="Skip payload existence, size and hash checks.")
    args = parser.parse_args()
    try:
        report = validate_multimodal_manifest(
            args.manifest, args.payload_root, verify_payloads=not args.metadata_only
        )
    except MultimodalManifestError as exc:
        print(json.dumps({"status": "blocked", "error": str(exc)}, indent=2), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
