"""Execute the bounded Ocean -> Exposure -> Lobby -> AI investigation pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.ai_knowledge_review import investigate_lobby
from aurora.knowledge_exposure import build_knowledge_exposure
from aurora.knowledge_lobby import build_knowledge_lobby
from aurora.ocean_crawler import crawl_knowledge_ocean


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-url", action="append", required=True)
    parser.add_argument("--allowed-domains", required=True, help="Comma-separated explicit host allowlist")
    parser.add_argument("--output-root", default="data/knowledge-lobby-run")
    parser.add_argument("--max-pages", type=int, default=5)
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--delay-seconds", type=float, default=2.0)
    parser.add_argument("--source-profiles", default="configs/knowledge-source-profiles.example.json")
    args = parser.parse_args()

    root = Path(args.output_root)
    raw_dir = root / "raw"
    exposure_dir = root / "exposure"
    lobby_path = root / "lobby" / "lobby.json"
    review_path = root / "reports" / "ai-review.json"
    domains = [item.strip() for item in args.allowed_domains.split(",") if item.strip()]

    crawl = crawl_knowledge_ocean(
        args.seed_url, domains, raw_dir,
        max_pages=args.max_pages, max_depth=args.max_depth,
        delay_seconds=args.delay_seconds,
    )
    exposure = build_knowledge_exposure(
        raw_dir / "crawl-manifest.json",
        output_dir=exposure_dir,
        source_profiles_path=args.source_profiles,
    )
    lobby = build_knowledge_lobby(
        exposure_dir / "knowledge-exposure-ledger.jsonl",
        crawl_root=raw_dir,
        output_path=lobby_path,
    )
    review = investigate_lobby(lobby_path, review_path)
    summary = {
        "crawl_pages": crawl["document_count"],
        "exposure_observations": exposure["observation_count"],
        "lobby_sources": lobby["source_count"],
        "lobby_claims": lobby["claim_count"],
        "ai_assessments": review["summary"]["ai_assessment_count"],
        "provider_errors": review["summary"]["provider_error_count"],
        "knowledge_bucket_counts": review["summary"]["knowledge_bucket_counts"],
        "training_started": False,
        "weights_changed": False,
        "report": str(review_path),
    }
    (root / "pipeline-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
