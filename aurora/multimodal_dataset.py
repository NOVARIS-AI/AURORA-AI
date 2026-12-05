"""Read only exact-hash AAIA-approved samples after split integrity checks."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aurora.dataset_splits import validate_dataset_splits
from aurora.learning_gate import LearningGateError, verify_learning_gate_approval


class MultimodalDatasetError(ValueError):
    """Raised when a staged dataset cannot safely be opened for training."""


@dataclass(frozen=True)
class VerifiedSample:
    sample_id: str
    source_id: str
    modality: str
    split: str
    content_sha256: str
    media_type: str
    metadata: dict[str, Any]
    artifact_path: Path
    raw_bytes: bytes | None = None

    def read_bytes(self) -> bytes:
        """Read lazily and recheck the exact approved hash before decoding."""
        try:
            data = self.raw_bytes if self.raw_bytes is not None else self.artifact_path.read_bytes()
        except OSError as exc:
            raise MultimodalDatasetError(f"Cannot read approved sample {self.sample_id}: {exc}") from exc
        if hashlib.sha256(data).hexdigest() != self.content_sha256:
            raise MultimodalDatasetError(f"Artifact changed after approval; SHA-256 mismatch for {self.sample_id}.")
        return data


def _read_json(path: str | Path, label: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MultimodalDatasetError(f"Cannot read {label}: {exc}") from exc


def _safe_file(root: Path, relative: str, max_bytes: int) -> Path:
    candidate_rel = Path(relative)
    if not relative or candidate_rel.is_absolute() or any(part in {"..", ""} for part in candidate_rel.parts):
        raise MultimodalDatasetError("Artifact reference must be a safe relative path.")
    root_real = root.resolve(strict=True)
    cursor = root
    for part in candidate_rel.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise MultimodalDatasetError("Symlinks are not accepted in training dataset paths.")
    path = (root / candidate_rel).resolve(strict=True)
    if not path.is_relative_to(root_real) or not path.is_file():
        raise MultimodalDatasetError("Artifact must be a regular file inside the staging root.")
    if path.stat().st_size <= 0 or path.stat().st_size > max_bytes:
        raise MultimodalDatasetError("Artifact is empty or exceeds the configured size limit.")
    return path


def load_verified_dataset(
    *,
    manifest_path: str | Path,
    staging_root: str | Path,
    intake_report_path: str | Path,
    aaia_report_path: str | Path,
    split_assignments_path: str | Path,
    max_artifact_bytes: int = 50 * 1024 * 1024,
) -> tuple[list[VerifiedSample], dict[str, Any]]:
    """Verify every sample again at read time and return immutable sample records."""
    manifest = _read_json(manifest_path, "dataset manifest")
    records = manifest.get("records") if isinstance(manifest, dict) else manifest
    if not isinstance(records, list):
        raise MultimodalDatasetError("Dataset manifest must be a list or contain a records list.")
    intake = _read_json(intake_report_path, "AAIA intake report")
    assignments_payload = _read_json(split_assignments_path, "split assignments")
    assignments = (
        assignments_payload.get("assignments")
        if isinstance(assignments_payload, dict)
        else assignments_payload
    )
    if not isinstance(assignments, list):
        raise MultimodalDatasetError("Split assignment file must be a list or contain assignments.")
    try:
        split_report = validate_dataset_splits(records, intake, assignments)
    except ValueError as exc:
        raise MultimodalDatasetError(str(exc)) from exc

    split_by_id = {item["sample_id"]: item["split"] for item in assignments}
    intake_by_id = {
        item["sample_id"]: item
        for item in intake["results"]
        if isinstance(item, dict) and isinstance(item.get("sample_id"), str)
    }
    root = Path(staging_root)
    if not root.is_dir():
        raise MultimodalDatasetError("staging_root must be an existing directory.")

    samples: list[VerifiedSample] = []
    for record in records:
        sample_id = record["sample_id"]
        receipt = intake_by_id[sample_id]
        if receipt.get("content_sha256") != record.get("content_sha256"):
            raise MultimodalDatasetError(f"Intake receipt hash differs from manifest for {sample_id}.")
        if receipt.get("modality") != record.get("modality"):
            raise MultimodalDatasetError(f"Intake receipt modality differs from manifest for {sample_id}.")
        if receipt.get("artifact_ref") != record.get("artifact_ref"):
            raise MultimodalDatasetError(f"Intake receipt path differs from manifest for {sample_id}.")
        if receipt.get("aaia_candidate_id") is None:
            raise MultimodalDatasetError(f"Missing AAIA candidate receipt for {sample_id}.")
        try:
            aaia_receipt = verify_learning_gate_approval(
                str(aaia_report_path),
                kind="traditional_training_data",
                content_sha256=record["content_sha256"],
            )
        except LearningGateError as exc:
            raise MultimodalDatasetError(f"AAIA approval could not be re-verified for {sample_id}: {exc}") from exc
        if aaia_receipt.get("candidate_id") != receipt.get("aaia_candidate_id"):
            raise MultimodalDatasetError(f"AAIA candidate ID differs from intake receipt for {sample_id}.")
        path = _safe_file(root, record["artifact_ref"], max_artifact_bytes)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != record["content_sha256"]:
            raise MultimodalDatasetError(f"Artifact changed after intake; SHA-256 mismatch for {sample_id}.")
        samples.append(VerifiedSample(
            sample_id=sample_id,
            source_id=record["source_id"],
            modality=record["modality"],
            split=split_by_id[sample_id],
            content_sha256=digest,
            media_type=record["media_type"],
            metadata=dict(record["metadata"]),
            artifact_path=path,
            raw_bytes=None,
        ))
    return samples, split_report
