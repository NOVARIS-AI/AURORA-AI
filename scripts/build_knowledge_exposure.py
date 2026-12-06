"""Build AURORA's automatic exposure ledger from a Knowledge Ocean crawl."""
from __future__ import annotations

import argparse
import json

from aurora.knowledge_exposure import KnowledgeExposureError, build_knowledge_exposure


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crawl-manifest", required=True)
    parser.add_argument("--output-dir", default="data/knowledge-ocean/exposure")
    parser.add_argument("--source-profiles", default=None)
    args = parser.parse_args()
    try:
        report = build_knowledge_exposure(
            args.crawl_manifest,
            output_dir=args.output_dir,
            source_profiles_path=args.source_profiles,
        )
    except (OSError, ValueError, KnowledgeExposureError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
