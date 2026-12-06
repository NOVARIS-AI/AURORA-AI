"""Run AI investigators against a staged Knowledge Lobby JSON file."""
from __future__ import annotations
import argparse
import json
from aurora.ai_knowledge_review import AIKnowledgeReviewError, investigate_lobby


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lobby", required=True, help="Schema v1 Knowledge Lobby JSON")
    parser.add_argument("--output", default="reports/knowledge-lobby-ai-review.json")
    parser.add_argument("--timeout", type=int, default=45)
    args = parser.parse_args()
    try:
        result = investigate_lobby(args.lobby, args.output, timeout_seconds=args.timeout)
    except (OSError, ValueError, AIKnowledgeReviewError) as exc:
        parser.error(str(exc))
    print(json.dumps(result["summary"], indent=2))
    print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
