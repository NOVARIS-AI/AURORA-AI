"""Generate the procedural multimodal evaluation set, or score predictions against it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.multimodal_eval import generate_eval_set, load_eval_set, score_by_modality
from aurora.practical_eval import read_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="write tasks.jsonl, assets/ and manifest.json")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--per-modality", type=int, default=30)
    build.add_argument("--seed", type=int, default=0)
    score = sub.add_parser("score", help="score a predictions file per modality")
    score.add_argument("--data-dir", type=Path, required=True)
    score.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        manifest = generate_eval_set(args.output, per_modality=args.per_modality, seed=args.seed)
        print(json.dumps(manifest["counts"]))
    else:
        tasks = load_eval_set(args.data_dir)
        print(json.dumps(score_by_modality(tasks, read_predictions(args.predictions)), indent=2))


if __name__ == "__main__":
    main()
