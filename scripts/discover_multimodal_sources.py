"""Inventory public Hugging Face dataset candidates across modalities."""
from __future__ import annotations
import argparse
import json
from aurora.modality_discovery import discover_modality_candidates, ModalityDiscoveryError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/dataset-discovery/multimodal-source-candidates.json")
    parser.add_argument("--max-datasets", type=int, default=24)
    parser.add_argument("--per-search", type=int, default=3)
    args = parser.parse_args()
    try:
        report = discover_modality_candidates(args.output, max_datasets=args.max_datasets, per_search=args.per_search)
    except (OSError, ModalityDiscoveryError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "candidate_count": report["candidate_count"],
        "metadata_captured": report["metadata_captured"],
        "modality_candidate_counts": report["modality_candidate_counts"],
        "report": args.output,
        "training_approved": False,
        "training_started": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
