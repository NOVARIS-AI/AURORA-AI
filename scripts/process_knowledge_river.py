"""Process registered local knowledge datasets into a provenance-linked bundle."""
import argparse

from aurora.knowledge_river import KnowledgeRiverError, process_knowledge_river


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="data/manifest.jsonl")
    parser.add_argument("--aaia-gate-report", required=True, help="AAIA report approving every selected knowledge source hash")
    parser.add_argument("--output", default="knowledge/river-bundle.json")
    parser.add_argument(
        "--splits", nargs="+", choices=("train", "validation", "test", "knowledge"),
        default=("knowledge",), help="Registered dataset splits to process (default: knowledge)",
    )
    args = parser.parse_args()

    try:
        bundle = process_knowledge_river(args.registry, args.output, aaia_gate_report_path=args.aaia_gate_report, splits=tuple(args.splits))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    summary = bundle["summary"]
    print(f"Sources processed: {summary['source_count']}")
    print(f"Unique text segments: {summary['unique_segment_count']}")
    print(f"Exact duplicate segments linked: {summary['exact_duplicate_segment_count']}")
    print(f"Topic groups (keyword heuristic): {summary['topic_group_count']}")
    print(f"Unverified candidate claims: {summary['candidate_claim_count']}")
    print(f"Sources pending rights review: {summary['sources_pending_rights_review']}")
    print(f"Knowledge River bundle: {args.output}")
    print("No claims were verified and no model training was performed.")


if __name__ == "__main__":
    main()
