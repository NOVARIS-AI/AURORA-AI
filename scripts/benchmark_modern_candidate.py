"""Run a synthetic execution benchmark for the modern AURORA candidate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.compute_benchmark import benchmark_candidate
from aurora.modern_transformer import ModernTransformerConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model-modern-70m-research.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=512,
                        help="Defaults to a conservative 512-token smoke test; use the configured context length for a full-context memory check.")
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--measured-steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", default="modern-candidate-compute-benchmark.json")
    args = parser.parse_args()

    config = ModernTransformerConfig.from_json(args.config)
    report = benchmark_candidate(
        config, device_name=args.device, batch_size=args.batch_size,
        sequence_length=args.sequence_length, warmup_steps=args.warmup_steps,
        measured_steps=args.measured_steps, seed=args.seed,
    )
    destination = Path(args.report)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
