"""Preflight a proposed corpus before the first AURORA training run.

This tool checks data integrity, provenance fields, and whether the configured
contiguous train/validation split is long enough. It cannot determine legal
permission, factual quality, or whether a corpus is representative.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from aurora.config import ModelConfig, load_training_config
from aurora.data import split_tokens
from aurora.dataset_audit import audit_text_corpus
from aurora.tokenizer import ByteTokenizer


def prepare_training_report(
    data_path: str | Path,
    *,
    config_path: str | Path | None = None,
    source: str = "unspecified",
    license_name: str = "unspecified",
    permission_basis: str = "unspecified",
    rights_review_confirmed: bool = False,
) -> dict[str, Any]:
    """Return a machine-readable readiness report without starting training."""
    path = Path(data_path)
    config_values = load_training_config(config_path) if config_path else {}
    config = ModelConfig.from_dict(config_values)
    validation_fraction = float(config_values.get("validation_fraction", 0.1))

    audit = audit_text_corpus(
        path,
        source=source,
        license_name=license_name,
        permission_basis=permission_basis,
    )
    if audit["empty_corpus"]:
        raise ValueError("Training corpus contains no non-whitespace text.")

    raw = path.read_bytes()
    token_ids = ByteTokenizer().encode(raw.decode("utf-8", errors="strict"))
    tokens = torch.tensor(token_ids, dtype=torch.long)
    reasons: list[str] = []
    split_summary: dict[str, int] | None = None
    try:
        train_tokens, validation_tokens = split_tokens(
            tokens, validation_fraction, config.block_size
        )
        split_summary = {
            "total_tokens": int(tokens.numel()),
            "train_tokens": int(train_tokens.numel()),
            "validation_tokens": int(validation_tokens.numel()),
            "context_gap_tokens": config.block_size,
        }
    except ValueError as exc:
        reasons.append(str(exc))

    if not audit["provenance"]["fields_complete"]:
        reasons.append("Dataset source, exact licence, or permission basis is missing.")
    if not rights_review_confirmed:
        reasons.append(
            "Rights review has not been explicitly confirmed; automated checks cannot establish permission."
        )

    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ready_for_training_experiment" if not reasons else "blocked",
        "training_started": False,
        "data_file": path.name,
        "data_sha256": hashlib.sha256(raw).hexdigest(),
        "dataset_audit": audit,
        "model_config": config.to_dict(),
        "validation_fraction": validation_fraction,
        "split": split_summary,
        "rights_review": {
            "confirmed_by_operator": rights_review_confirmed,
            "automated_legal_verification": False,
            "registry_status": "requires_human_review",
        },
        "blocking_reasons": reasons,
        "limitations": [
            "This is a preflight check, not a training run.",
            "Complete provenance fields do not prove that training is legally permitted.",
            "The check does not assess factual accuracy, dataset quality, representativeness, or contamination.",
            "A valid split does not guarantee enough data to train a useful model.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Candidate UTF-8 plain-text corpus")
    parser.add_argument("--config", help="Optional training JSON config")
    parser.add_argument("--source", default="unspecified", help="Dataset publisher and source")
    parser.add_argument("--license", dest="license_name", default="unspecified", help="Exact licence")
    parser.add_argument("--permission", default="unspecified", help="Documented permission basis")
    parser.add_argument(
        "--confirm-rights-reviewed",
        action="store_true",
        help="Confirm that the original terms were reviewed and permit this intended training use",
    )
    parser.add_argument("--output", default="experiments/training-readiness.json")
    args = parser.parse_args()

    try:
        report = prepare_training_report(
            args.data,
            config_path=args.config,
            source=args.source,
            license_name=args.license_name,
            permission_basis=args.permission,
            rights_review_confirmed=args.confirm_rights_reviewed,
        )
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    print(f"Readiness status: {report['status']}")
    if report["split"]:
        print(
            "Tokens: "
            f"{report['split']['total_tokens']} total, "
            f"{report['split']['train_tokens']} train, "
            f"{report['split']['validation_tokens']} validation"
        )
    for reason in report["blocking_reasons"]:
        print(f"BLOCKED: {reason}")
    print(f"Saved report: {output}")
    print("No model was trained and no checkpoint was created.")


if __name__ == "__main__":
    main()
