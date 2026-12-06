from __future__ import annotations

import argparse

from aurora.onet_knowledge import collect_onet


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect bounded O*NET 31.0 occupational text")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pause-seconds", type=float, default=0.25)
    args = parser.parse_args()
    print(collect_onet(args.output_dir, pause_seconds=args.pause_seconds))


if __name__ == "__main__":
    main()
