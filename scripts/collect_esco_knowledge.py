from __future__ import annotations

import argparse

from aurora.esco_knowledge import LANGUAGES, collect_esco


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect bounded multilingual ESCO occupational and skill concept text")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--languages", default=",".join(LANGUAGES))
    parser.add_argument("--pages-per-type-language", type=int, default=1)
    parser.add_argument("--page-size", type=int, default=20)
    parser.add_argument("--pause-seconds", type=float, default=0.25)
    parser.add_argument("--version", default="v1.2.0")
    args = parser.parse_args()
    report = collect_esco(
        args.output_dir,
        languages=tuple(part.strip() for part in args.languages.split(",") if part.strip()),
        pages_per_type_language=args.pages_per_type_language,
        page_size=args.page_size,
        pause_seconds=args.pause_seconds,
        version=args.version,
    )
    print(report)


if __name__ == "__main__":
    main()
