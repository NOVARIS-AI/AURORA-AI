from __future__ import annotations

import argparse

from aurora.openstax_knowledge import collect_openstax_textbooks


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect bounded OpenStax CC BY 4.0 textbook text")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--per-book", type=int, default=10)
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()
    report = collect_openstax_textbooks(
        args.output_dir, per_book=args.per_book, start_index=args.start_index
    )
    print(report)


if __name__ == "__main__":
    main()
