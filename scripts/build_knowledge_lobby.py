"""Build a Knowledge Lobby from the AURORA Knowledge Exposure ledger."""
from __future__ import annotations
import argparse
import json
from aurora.knowledge_lobby import KnowledgeLobbyError, build_knowledge_lobby


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", required=True, help="knowledge-exposure-ledger.jsonl")
    parser.add_argument("--crawl-root", required=True, help="Root directory containing staged page artifacts")
    parser.add_argument("--output", default="data/knowledge-lobby/lobby.json")
    parser.add_argument("--max-sources", type=int, default=24)
    parser.add_argument("--max-claims-per-source", type=int, default=8)
    args = parser.parse_args()
    try:
        result = build_knowledge_lobby(
            args.ledger, crawl_root=args.crawl_root, output_path=args.output,
            max_sources=args.max_sources,
            max_claims_per_source=args.max_claims_per_source,
        )
    except (OSError, ValueError, KnowledgeLobbyError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "status": "knowledge_lobby_ready",
        "source_count": result["source_count"],
        "claim_count": result["claim_count"],
        "output": args.output,
        "training_started": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
