"""Find source-linked evidence candidates for Knowledge River claims."""
import argparse

from aurora.evidence_review import EvidenceReviewError, review_knowledge_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", default="knowledge/river-bundle.json")
    parser.add_argument("--output", default="knowledge/evidence-review.json")
    parser.add_argument("--minimum-overlap", type=float, default=0.25)
    parser.add_argument("--maximum-evidence-per-claim", type=int, default=8)
    args = parser.parse_args()
    try:
        result = review_knowledge_bundle(
            args.bundle,
            args.output,
            minimum_overlap=args.minimum_overlap,
            maximum_evidence_per_claim=args.maximum_evidence_per_claim,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    summary = result["summary"]
    print(f"Claims reviewed: {summary['claim_count']}")
    print(f"Claims with evidence candidates: {summary['claims_with_evidence_candidates']}")
    print(f"Claims without matching candidates: {summary['claims_without_evidence_candidates']}")
    print(f"Evidence review: {args.output}")
    print("All claims remain unverified; no truth scores or training approvals were produced.")


if __name__ == "__main__":
    main()
