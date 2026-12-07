"""Audit the AURORA training constitution without launching training."""
from __future__ import annotations
import argparse
import json
from aurora.training_constitution import load_constitution

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--constitution", default="configs/training-constitution.json")
    parser.add_argument("--ontology", default="configs/universal-subject-ontology.json")
    args = parser.parse_args()
    data = load_constitution(args.constitution, args.ontology)
    print(json.dumps({
        "status": "valid_specification_not_training",
        "version": data["version"],
        "capability_domains": len(data["capability_domains"]),
        "training_stages": len(data["training_stages"]),
        "objective_families": len(data["objective_families"]),
        "training_launch": data["roadmap_status"]["training_launch"],
    }, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
