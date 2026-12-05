"""Record an explicit human review decision for one registered dataset."""
import argparse

from aurora.dataset_review import DatasetReviewError, record_dataset_review


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="data/manifest.jsonl")
    parser.add_argument("--ledger", default="data/review-ledger.jsonl")
    parser.add_argument("--dataset-sha256", required=True)
    parser.add_argument("--reviewer", required=True, help="Name or role of the human reviewer")
    parser.add_argument("--review-basis", required=True, help="Record the exact licence/permission checks performed")
    parser.add_argument("--decision", required=True, choices=("approved", "rejected"))
    args = parser.parse_args()
    try:
        row = record_dataset_review(
            args.registry, args.ledger,
            dataset_sha256=args.dataset_sha256,
            reviewer=args.reviewer,
            review_basis=args.review_basis,
            decision=args.decision,
        )
    except (OSError, DatasetReviewError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Recorded {row['decision']} review for {row['dataset_name']}")
    print(f"Scope: {row['scope']}; ledger: {args.ledger}")
    print("This is a human attestation, not independent legal certification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
