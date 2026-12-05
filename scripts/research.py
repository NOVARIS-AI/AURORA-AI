"""Run and compare reproducible AURORA research benchmarks."""

import argparse
from pathlib import Path

from aurora.research import (
    append_experiment,
    load_experiments,
    render_comparison_report,
    run_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Benchmark one checkpoint")
    run_parser.add_argument("--checkpoint", required=True)
    run_parser.add_argument("--train-data", required=True)
    run_parser.add_argument("--eval-data", required=True)
    run_parser.add_argument("--registry", default="experiments/research.jsonl")
    run_parser.add_argument("--batch-size", type=int, default=16)
    run_parser.add_argument("--device", choices=("cpu", "cuda"))

    report_parser = subparsers.add_parser("report", help="Compare compatible registry records")
    report_parser.add_argument("--registry", default="experiments/research.jsonl")
    report_parser.add_argument("--output", default="experiments/research-report.md")

    args = parser.parse_args()
    if args.command == "run":
        try:
            record = run_benchmark(
                checkpoint_path=args.checkpoint,
                training_data_path=args.train_data,
                evaluation_data_path=args.eval_data,
                batch_size=args.batch_size,
                device=args.device,
            )
            append_experiment(record, args.registry)
        except (OSError, UnicodeDecodeError, KeyError, ValueError) as exc:
            parser.error(str(exc))
        metrics = record["metrics"]
        print(f"Benchmark: {record['benchmark']}")
        print(f"Model loss: {metrics['model_loss_nats_per_byte']:.6f} nats/byte")
        print(f"Uniform baseline: {metrics['uniform_loss_nats_per_byte']:.6f}")
        print(f"Training unigram baseline: {metrics['training_unigram_loss_nats_per_byte']:.6f}")
        print(f"Unique parameters: {record['model']['unique_parameter_count']:,}")
        print(f"Saved research record: {args.registry}")
        print("No external AI-provider API was used.")
    else:
        try:
            records = load_experiments(args.registry)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        report = render_comparison_report(records)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(report, encoding="utf-8")
        print(f"Compared {len(records)} records.")
        print(f"Saved report: {output}")


if __name__ == "__main__":
    main()
