"""Torch-free preflight validation for a proposed AURORA text-training corpus.

This module deliberately does not import the model or PyTorch, so lightweight
CPU discovery runners can verify exact corpus bytes and rights receipts.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aurora.training_rights_gate import verify_training_rights


@dataclass(frozen=True)
class PreflightSample:
    sample_id: str
    source_id: str
    content_sha256: str
    path: Path
    split: str

    def read_bytes(self) -> bytes:
        return self.path.read_bytes()


def validate_text_corpus(
    *, manifest_path: str | Path, corpus_root: str | Path, rights_report_path: str | Path
) -> dict[str, Any]:
    """Validate exact bytes, UTF-8, split isolation and receipts without training."""
    manifest_file = Path(manifest_path)
    root = Path(corpus_root).resolve()
    try:
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read corpus manifest: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Unsupported text corpus manifest schema.")
    if payload.get("purpose") != "aurora_text_model_training":
        raise ValueError("Manifest purpose must be aurora_text_model_training.")
    if payload.get("corpus_status") not in {
        "rights_cleared_candidate_corpus", "automated_policy_screened_candidate_corpus"
    }:
        raise ValueError("Corpus is not explicitly marked as a rights-screened candidate corpus.")
    rows = payload.get("samples")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest must contain a non-empty samples list.")

    samples: list[PreflightSample] = []
    seen: set[str] = set()
    source_splits: dict[str, set[str]] = {}
    split_counts = {"train": 0, "validation": 0, "test": 0}
    split_bytes = {"train": 0, "validation": 0, "test": 0}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each manifest sample must be an object.")
        sample_id, source_id = row.get("sample_id"), row.get("source_id")
        digest, relative, split = row.get("content_sha256"), row.get("path"), row.get("split")
        if not all(isinstance(v, str) and v.strip() for v in (sample_id, source_id, digest, relative, split)):
            raise ValueError("Every sample needs sample_id, source_id, content_sha256, path and split.")
        if sample_id in seen:
            raise ValueError(f"Duplicate sample_id: {sample_id}.")
        seen.add(sample_id)
        if split not in split_counts:
            raise ValueError(f"Invalid split for {sample_id}: {split}.")
        if row.get("content_origin") != "externally_authored" or row.get("chatgpt_generated") is not False:
            raise ValueError(f"Sample {sample_id} must be externally authored and explicitly not ChatGPT-generated.")
        if row.get("training_use") != "model_training":
            raise ValueError(f"Sample {sample_id} is not declared for model_training.")
        sample_path = (root / relative).resolve()
        if root not in sample_path.parents or not sample_path.is_file():
            raise ValueError(f"Sample path escapes corpus root or is missing: {relative}.")
        raw = sample_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for sample {sample_id}.")
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Sample {sample_id} is not valid UTF-8 text.") from exc
        if not decoded.strip():
            raise ValueError(f"Sample {sample_id} is empty.")
        samples.append(PreflightSample(sample_id, source_id, digest, sample_path, split))
        source_splits.setdefault(source_id, set()).add(split)
        split_counts[split] += 1
        split_bytes[split] += len(raw)

    leakage = {source: sorted(parts) for source, parts in source_splits.items() if len(parts) != 1}
    if leakage:
        raise ValueError(f"Source leakage across train/validation/test splits: {dict(list(leakage.items())[:5])}.")
    empty = [name for name, count in split_counts.items() if count == 0]
    if empty:
        raise ValueError(f"Corpus needs non-empty train, validation and test splits; missing {empty}.")
    rights = verify_training_rights(samples, rights_report_path)
    return {
        "schema_version": 1,
        "status": "preflight_passed",
        "training_started": False,
        "weights_updated": False,
        "sample_count": len(samples),
        "source_count": len({sample.source_id for sample in samples}),
        "split_sample_counts": split_counts,
        "split_bytes": split_bytes,
        "rights_receipt_status": rights["status"],
        "legal_clearance_certified": False,
        "issuer_authenticity_verified": False,
        "note": (
            "Preflight confirms file hashes, UTF-8 validity, source-isolated splits, and "
            "matching supplied evidence receipts. It does not authenticate rights holders "
            "or independently establish legal permission."
        ),
    }
