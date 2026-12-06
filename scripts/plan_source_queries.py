#!/usr/bin/env python3
"""Generate bounded source-native query directions; never fetch source content."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.global_knowledge_discovery import load_global_catalog
from aurora.source_query_planner import load_query_profiles, build_source_query_tasks
from aurora.subject_ontology import load_ontology


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ontology", default="configs/universal-subject-ontology.json")
    parser.add_argument("--catalog", default="configs/global-knowledge-discovery.json")
    parser.add_argument("--profiles", default="configs/source-query-profiles.json")
    parser.add_argument("--output", default="data/knowledge-ocean/triage/source-query-directions.json")
    parser.add_argument("--subject-id", action="append")
    parser.add_argument("--pathway", action="append")
    parser.add_argument("--language", action="append")
    parser.add_argument("--geography", default="global")
    parser.add_argument("--per-subject-source-limit", type=int, default=12)
    args = parser.parse_args()
    plan = build_source_query_tasks(
        load_ontology(args.ontology), load_global_catalog(args.catalog),
        load_query_profiles(args.profiles), subject_ids=args.subject_id,
        learning_pathways=args.pathway, languages=args.language,
        geography=args.geography, per_subject_source_limit=args.per_subject_source_limit,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in plan.items() if key != "tasks"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
