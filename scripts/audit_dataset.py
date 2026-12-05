"""Create a provenance and quality audit for a UTF-8 text corpus."""

import argparse
import json
from pathlib import Path

from aurora.dataset_audit import audit_text_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to a UTF-8 plain-text corpus")
    parser.add_argument("--source", default="", help="Dataset name, publisher, or source URL")
    parser.add_argument("--license", dest="license_name", default="", help="Exact licence identifier or documented status")
    parser.add_argument("--permission", default="", help="Documented basis permitting this intended use")
    parser.add_argument("--output", default="experiments/dataset-audit.json", help="JSON audit output path")
    parser.add_argument(
        "--require-complete-provenance",
        action="store_true",
        help="Exit non-zero when source, licence, or permission information is missing",
    )
    args = parser.parse_args()

    try:
        report = audit_text_corpus(
            args.data,
            source=args.source,
            license_name=args.license_name,
            permission_basis=args.permission,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    if report["empty_corpus"]:
        parser.error("Corpus contains no non-whitespace text.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Dataset: {report['dataset_name']}")
    print(f"SHA-256: {report['sha256']}")
    print(f"Bytes: {report['bytes']} | non-empty lines: {report['nonempty_line_count']}")
    print(
        "Exact duplicate non-empty lines: "
        f"{report['duplicate_nonempty_line_count']}"
    )
    print(
        "Provenance fields: "
        + ("complete" if report["provenance"]["fields_complete"] else "INCOMPLETE")
    )
    print("Rights review: required; this tool does not certify legal clearance.")
    print(f"Audit report: {output}")

    if args.require_complete_provenance and not report["provenance"]["fields_complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
