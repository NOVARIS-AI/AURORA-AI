"""Create open-world subject expansion and proposal-search directions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aurora.global_knowledge_discovery import load_global_catalog
from aurora.source_query_planner import build_source_query_tasks, load_query_profiles
from aurora.subject_expansion import (
    build_subject_expansion_plan, collect_unmapped_subject_proposals, read_jsonl,
)
from aurora.subject_ontology import load_ontology


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ontology", default="configs/universal-subject-ontology.json")
    parser.add_argument("--catalog", default="configs/global-knowledge-discovery.json")
    parser.add_argument("--profiles", default="configs/source-query-profiles.json")
    parser.add_argument("--input", action="append", default=[], help="Existing JSONL metadata input; repeatable")
    parser.add_argument("--output", default="data/knowledge-ocean/triage/subject-expansion-directions.json")
    parser.add_argument("--proposal-query-output", default="data/knowledge-ocean/triage/subject-proposal-query-directions.json")
    parser.add_argument("--max-proposals", type=int, default=500)
    parser.add_argument("--max-directions", type=int, default=5000)
    args = parser.parse_args()

    ontology = load_ontology(args.ontology)
    records = read_jsonl(args.input)
    proposals = collect_unmapped_subject_proposals(records, ontology, limit=args.max_proposals)
    plan = build_subject_expansion_plan(ontology, proposals, max_directions=args.max_directions)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")

    proposal_queries = build_source_query_tasks(
        ontology,
        load_global_catalog(args.catalog),
        load_query_profiles(args.profiles),
        subject_ids=[],
        subject_proposals=proposals,
        learning_pathways=[
            "formal", "non_formal", "informal", "experiential",
            "apprenticeship", "community_transmitted", "self_directed", "research",
        ],
        languages=["en"],
        geography="global",
        per_subject_source_limit=12,
    )
    proposal_output = Path(args.proposal_query_output)
    proposal_output.parent.mkdir(parents=True, exist_ok=True)
    proposal_output.write_text(
        json.dumps(proposal_queries, ensure_ascii=False, indent=2) + "\\n",
        encoding="utf-8",
    )

    print(json.dumps({
        "canonical_subject_count": plan["canonical_subject_count"],
        "unverified_proposal_count": plan["unverified_proposal_count"],
        "direction_count": plan["direction_count"],
        "proposal_query_task_count": proposal_queries["query_task_count"],
        "output": str(output),
        "proposal_query_output": str(proposal_output),
        "fetch_authorized": False,
        "training_approved": False,
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
