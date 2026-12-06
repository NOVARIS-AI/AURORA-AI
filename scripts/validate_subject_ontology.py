#!/usr/bin/env python3
"""Validate the AURORA universal subject ontology and print a compact report."""
from __future__ import annotations
import argparse
import json
from aurora.subject_ontology import load_ontology


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="configs/universal-subject-ontology.json")
    args = parser.parse_args()
    data = load_ontology(args.input)
    roots = sum(row.get("parent_id") is None for row in data["subjects"])
    print(json.dumps({
        "ontology_id": data["ontology_id"],
        "version": data["version"],
        "subjects": len(data["subjects"]),
        "roots": roots,
        "frameworks": len(data.get("frameworks", [])),
        "curriculum_crosswalks": len(data.get("curriculum_crosswalks", [])),
        "valid": True,
        "taxonomy_is_training_text": False,
        "training_approved": False
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
