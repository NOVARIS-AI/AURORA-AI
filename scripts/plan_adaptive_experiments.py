"""Generate bounded experiment proposals from an AAIA review report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.experiment_planner import generate_experiment_plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-report", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-experiments", type=int, default=6)
    parser.add_argument("--max-steps-per-experiment", type=int, default=100)
    parser.add_argument("--minimum-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    report = json.loads(Path(args.review_report).read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("observed_capability_gaps"), list):
        parser.error("review report must contain an observed_capability_gaps list.")
    plan = generate_experiment_plan(
        report["observed_capability_gaps"],
        max_experiments=args.max_experiments,
        max_steps_per_experiment=args.max_steps_per_experiment,
        minimum_samples=args.minimum_samples,
        seed=args.seed,
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "experiment_plan_created",
        "experiments": plan["summary"]["experiment_count"],
        "output": str(destination),
        "execution_authorized": False,
        "training_started": False,
    }, indent=2))


if __name__ == "__main__":
    main()
