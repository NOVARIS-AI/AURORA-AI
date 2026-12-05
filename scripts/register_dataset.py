"""Audit and register a local UTF-8 corpus in AURORA's dataset manifest."""
import argparse

from aurora.dataset_registry import DatasetRegistryError, register_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to a UTF-8 plain-text dataset")
    parser.add_argument("--source", required=True, help="Dataset publisher or exact source")
    parser.add_argument("--license", dest="license_name", required=True, help="Exact licence or documented rights status")
    parser.add_argument("--permission", required=True, help="Documented basis for the intended use")
    parser.add_argument("--intended-use", required=True, help="How AURORA plans to use this dataset")
    parser.add_argument("--split", required=True, choices=("train", "validation", "test", "knowledge"))
    parser.add_argument("--registry", default="data/manifest.jsonl", help="Append-only manifest path")
    args = parser.parse_args()

    try:
        record = register_dataset(
            args.data,
            args.registry,
            source=args.source,
            license_name=args.license_name,
            permission_basis=args.permission,
            intended_use=args.intended_use,
            split=args.split,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Registered: {record['dataset_name']}")
    print(f"SHA-256: {record['sha256']}")
    print(f"Split: {record['split']}")
    print(f"Manifest: {args.registry}")
    print("Status: pending human rights review; registration is not legal clearance.")


if __name__ == "__main__":
    main()
