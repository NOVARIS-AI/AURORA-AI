"""Compare a fine-tuned Practical Track model with its base model on a fixed task set.

Reads saved predictions only; performs no model execution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.practical_eval import compare_models, load_tasks, read_predictions, summarize


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True, help="eval_tasks.jsonl")
    parser.add_argument("--base-predictions", required=True, help="predictions-<base_id>-base.jsonl")
    parser.add_argument("--tuned-predictions", required=True, help="predictions-<base_id>-tuned.jsonl")
    parser.add_argument("--output", default="reports/practical-model-comparison.json")
    args = parser.parse_args()
    tasks = load_tasks(args.tasks)
    report = compare_models(
        tasks, read_predictions(args.base_predictions), read_predictions(args.tuned_predictions)
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for line in summarize(report):
        print(line)
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
