#!/usr/bin/env python3
"""Build cross-modal reference links from text Knowledge Ocean JSONL records."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aurora.knowledge_links import build_knowledge_graph, load_jsonl, write_graph


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wikipedia", type=Path, default=Path("data/knowledge-ocean/wikipedia/wikipedia-knowledge.jsonl"))
    parser.add_argument("--wikidata", type=Path, default=Path("data/knowledge-ocean/wikidata/wikidata-knowledge.jsonl"))
    parser.add_argument("--additional-text", type=Path, default=Path("data/knowledge-ocean/additional-text"))
    parser.add_argument("--adaptive-wikipedia", type=Path, default=None, help="Optional bounded adaptive Wikipedia JSONL to merge into the graph.")
    parser.add_argument("--adaptive-text", type=Path, default=None, help="Optional root containing adaptive Wiktionary and research JSONL.")
    parser.add_argument("--output", type=Path, default=Path("data/knowledge-ocean/links/knowledge-graph.json"))
    args = parser.parse_args()
    inputs = []
    for name, path in (("wikipedia", args.wikipedia), ("wikidata", args.wikidata)):
        if path.exists():
            inputs.append((name, load_jsonl(path)))
    extra = args.additional_text
    for name, path in (("wiktionary", extra / "wiktionary" / "wiktionary-knowledge.jsonl"), ("openalex_crossref", extra / "research" / "research-metadata.jsonl"), ("arxiv_metadata", extra / "research" / "arxiv-metadata.jsonl"), ("europe_pmc_metadata", extra / "research" / "europe-pmc-metadata.jsonl"), ("institutional_metadata", extra / "institutional" / "institutional-metadata.jsonl")):
        if path.exists():
            inputs.append((name, load_jsonl(path)))
    if args.adaptive_wikipedia and args.adaptive_wikipedia.exists():
        inputs.append(("adaptive_wikipedia", load_jsonl(args.adaptive_wikipedia)))
    if args.adaptive_text:
        for name, path in (("adaptive_wiktionary", args.adaptive_text / "wiktionary" / "wiktionary-knowledge.jsonl"), ("adaptive_research", args.adaptive_text / "research" / "research-metadata.jsonl"), ("adaptive_arxiv", args.adaptive_text / "research" / "arxiv-metadata.jsonl"), ("adaptive_europe_pmc", args.adaptive_text / "research" / "europe-pmc-metadata.jsonl"), ("adaptive_institutional", args.adaptive_text / "institutional" / "institutional-metadata.jsonl")):
            if path.exists(): inputs.append((name, load_jsonl(path)))
    if not inputs:
        parser.error("No text source JSONL files found; run a text Knowledge Ocean collector first.")
    graph = build_knowledge_graph(inputs)
    write_graph(graph, args.output)
    print(json.dumps({"output": str(args.output), **graph["summary"],
                      "binary_assets_downloaded": graph["binary_assets_downloaded"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
