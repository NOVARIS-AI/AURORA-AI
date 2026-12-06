"""Review an AURORA Knowledge Lobby with a model running on this device."""
from __future__ import annotations

import argparse
import json

from aurora.local_lobby_review import LocalLobbyReviewError, review_lobby


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lobby", required=True, help="Knowledge Lobby JSON")
    parser.add_argument("--output", required=True, help="Assessment report JSON")
    parser.add_argument("--model", required=True, help="Name of an already-installed local model")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434",
                        help="Local OpenAI-compatible server; loopback only")
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()
    if args.timeout < 1 or args.timeout > 600:
        parser.error("--timeout must be between 1 and 600 seconds")
    try:
        report = review_lobby(
            args.lobby, args.output, endpoint=args.endpoint,
            model=args.model, timeout_seconds=args.timeout,
        )
    except (LocalLobbyReviewError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "status": "completed_with_errors" if report["error_count"] else "completed",
        "claims": report["claim_count"],
        "assessed": report["assessed_count"],
        "errors": report["error_count"],
        "training_started": False,
        "weights_changed": False,
        "output": args.output,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
