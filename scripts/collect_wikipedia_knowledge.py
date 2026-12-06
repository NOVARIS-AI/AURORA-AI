#!/usr/bin/env python3
"""Collect a bounded, attribution-preserving Wikipedia knowledge snapshot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.knowledge_ocean_registry import load_registry, validate_source_selection
from aurora.wikipedia_knowledge import DEFAULT_TOPICS, collect_wikipedia_knowledge


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="configs/knowledge-ocean-source-registry.json")
    parser.add_argument("--output-dir", default="data/knowledge-ocean/wikipedia")
    parser.add_argument("--topics", default=",".join(DEFAULT_TOPICS),
                        help="Comma-separated Wikipedia search topics.")
    parser.add_argument("--max-pages", type=int, default=100)
    parser.add_argument("--results-per-topic", type=int, default=5)
    parser.add_argument("--pause-seconds", type=float, default=0.5)
    parser.add_argument("--max-article-chars", type=int, default=60000)
    args = parser.parse_args()
    validate_source_selection(load_registry(args.registry), "text", ["wikipedia_en"])
    report = collect_wikipedia_knowledge(
        output_dir=Path(args.output_dir),
        topics=[item.strip() for item in args.topics.split(",") if item.strip()],
        max_pages=args.max_pages,
        results_per_topic=args.results_per_topic,
        pause_seconds=args.pause_seconds,
        max_article_chars=args.max_article_chars,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
