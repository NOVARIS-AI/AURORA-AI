#!/usr/bin/env python3
"""Collect bounded Wikidata entities for the text-only Knowledge Ocean lane."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.knowledge_ocean_registry import load_registry, validate_source_selection
from aurora.wikidata_knowledge import collect_wikidata_knowledge

DEFAULT_TOPICS = [
    "biology", "chemistry", "physics", "mathematics", "computer science",
    "history", "geography", "astronomy", "ecology", "engineering",
    "Nigeria", "medicine", "economics", "language", "literature",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="configs/knowledge-ocean-source-registry.json")
    parser.add_argument("--output-dir", default="data/knowledge-ocean/wikidata")
    parser.add_argument("--topics", default=",".join(DEFAULT_TOPICS))
    parser.add_argument("--max-entities", type=int, default=300)
    parser.add_argument("--results-per-topic", type=int, default=3)
    parser.add_argument("--pause-seconds", type=float, default=0.5)
    args = parser.parse_args()
    validate_source_selection(load_registry(args.registry), "text", ["wikidata"])
    report = collect_wikidata_knowledge(
        output_dir=Path(args.output_dir),
        topics=[item.strip() for item in args.topics.split(",") if item.strip()],
        max_entities=args.max_entities,
        results_per_topic=args.results_per_topic,
        pause_seconds=args.pause_seconds,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
