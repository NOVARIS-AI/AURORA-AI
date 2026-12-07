"""Estimate dense-model training compute without launching training."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from aurora.compute_estimator import estimate_dense_training

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=int, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--training-tokens", type=int)
    group.add_argument("--tokens-per-parameter", type=float)
    parser.add_argument("--peak-tflops", type=float)
    parser.add_argument("--utilization", type=float, default=0.30)
    parser.add_argument("--output")
    args = parser.parse_args()
    report = estimate_dense_training(parameters=args.parameters, training_tokens=args.training_tokens,
        tokens_per_parameter=args.tokens_per_parameter, peak_hardware_tflops=args.peak_tflops,
        utilization=args.utilization)
    rendered = json.dumps(report, indent=2)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
