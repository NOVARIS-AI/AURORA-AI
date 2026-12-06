"""Preflight validation for a proposed AURORA text-training corpus."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from aurora.text_pretraining import load_corpus
from aurora.training_rights_gate import verify_training_rights


def validate_text_corpus(
    *, manifest_path: str | Path, corpus_root: str | Path, rights_report_path: str | Path
) -> dict[str, Any]:
    """Validate hashes, split isolation, and exact-sample rights receipts without training."""
    samples, streams = load_corpus(manifest_path, corpus_root)
    rights = verify_training_rights(samples, rights_report_path)
    return {
        "schema_version": 1,
        "status": "preflight_passed",
        "training_started": False,
        "weights_updated": False,
        "sample_count": len(samples),
        "source_count": len({sample.source_id for sample in samples}),
        "split_sample_counts": {
            split: sum(sample.split == split for sample in samples)
            for split in ("train", "validation", "test")
        },
        "split_bytes": {split: stream.numel for split, stream in streams.items()},
        "rights_receipt_status": rights["status"],
        "legal_clearance_certified": False,
        "issuer_authenticity_verified": False,
        "note": (
            "Preflight confirms file hashes, UTF-8 validity, source-isolated splits, and "
            "matching supplied evidence receipts. It does not authenticate rights holders "
            "or independently establish legal permission."
        ),
    }
