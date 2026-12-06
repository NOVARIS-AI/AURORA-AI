from __future__ import annotations

import argparse

from aurora.wikibooks_knowledge import collect_wikibooks


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect bounded multilingual Wikibooks text")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--topics", required=True, help="Comma-separated topic queries")
    parser.add_argument("--languages", default="en,es,fr,de,pt,sw,ar,zh,hi,ja,ko,id")
    parser.add_argument("--per-topic-language", type=int, default=2)
    parser.add_argument("--pause-seconds", type=float, default=0.5)
    args = parser.parse_args()
    report = collect_wikibooks(
        args.output_dir,
        topics=[item.strip() for item in args.topics.split(",") if item.strip()],
        languages=tuple(item.strip() for item in args.languages.split(",") if item.strip()),
        per_topic_language=args.per_topic_language,
        pause_seconds=args.pause_seconds,
    )
    print(report)


if __name__ == "__main__":
    main()
