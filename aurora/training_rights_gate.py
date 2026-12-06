"""Fail-closed rights-evidence gate for real AURORA training runs.

This verifies that a separate rights-clearance receipt covers the exact bytes
being trained. It checks evidence structure and hashes; it cannot authenticate
the issuer, decide legal questions, or independently prove ownership.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse


class TrainingRightsGateError(ValueError):
    """Raised when rights evidence is missing, incomplete, or mismatched."""


_REQUIRED_TEXT = (
    "source_id",
    "permission_basis",
    "rights_holder_or_authority",
    "license_or_permission_reference",
    "reviewed_by",
    "reviewed_at",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _valid_evidence_url(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = urlparse(value.strip())
        # Accessing .port also validates malformed port syntax.
        _ = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and bool(parsed.hostname)
        and parsed.username is None
        and parsed.password is None
        and not any(char.isspace() for char in value)
    )


def verify_training_rights(
    samples: Iterable[Any],
    report_path: str | Path,
) -> dict[str, Any]:
    """Require one explicit training-scope clearance for every exact sample.

    The report is an externally supplied evidence receipt, not a legal
    certification. No AI verdict or dataset-card licence field can substitute
    for it.
    """
    try:
        payload = json.loads(Path(report_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingRightsGateError(f"Cannot read training rights report: {exc}") from exc

    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise TrainingRightsGateError("Unsupported training rights report schema.")
    if payload.get("purpose") != "aurora_model_training":
        raise TrainingRightsGateError("Rights report purpose must be aurora_model_training.")
    clearances = payload.get("clearances")
    if not isinstance(clearances, list):
        raise TrainingRightsGateError("Rights report must contain a clearances list.")

    by_sample: dict[str, dict[str, Any]] = {}
    for item in clearances:
        if not isinstance(item, dict):
            raise TrainingRightsGateError("Every clearance must be an object.")
        sample_id = item.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise TrainingRightsGateError("Every clearance needs a sample_id.")
        if sample_id in by_sample:
            raise TrainingRightsGateError(f"Duplicate rights clearance for {sample_id}.")
        by_sample[sample_id] = item

    try:
        sample_rows = list(samples)
    except TypeError as exc:
        raise TrainingRightsGateError("Training samples must be iterable.") from exc
    if not sample_rows:
        raise TrainingRightsGateError("Refusing an empty training sample set.")

    checked: list[str] = []
    for sample in sample_rows:
        sample_id = getattr(sample, "sample_id", None)
        source_id = getattr(sample, "source_id", None)
        digest = getattr(sample, "content_sha256", None)
        if not all(isinstance(value, str) and value.strip() for value in (sample_id, source_id, digest)):
            raise TrainingRightsGateError("Training sample is missing identity or SHA-256 metadata.")
        digest = digest.lower()
        if not _SHA256_RE.fullmatch(digest):
            raise TrainingRightsGateError(f"Sample {sample_id} has an invalid SHA-256 digest.")
        if sample_id in checked:
            raise TrainingRightsGateError(f"Duplicate training sample_id: {sample_id}.")
        item = by_sample.get(sample_id)
        if item is None:
            raise TrainingRightsGateError(f"No rights clearance exists for sample {sample_id}.")
        if item.get("status") != "approved_for_model_training":
            raise TrainingRightsGateError(f"Sample {sample_id} is not explicitly cleared for model training.")
        if item.get("source_id") != source_id:
            raise TrainingRightsGateError(f"Rights source_id mismatch for sample {sample_id}.")
        if item.get("content_sha256") != digest:
            raise TrainingRightsGateError(f"Rights SHA-256 mismatch for sample {sample_id}.")
        if item.get("scope") != "model_training":
            raise TrainingRightsGateError(f"Rights scope is not model_training for sample {sample_id}.")
        missing = [key for key in _REQUIRED_TEXT if not isinstance(item.get(key), str) or not item[key].strip()]
        if missing:
            raise TrainingRightsGateError(f"Rights clearance for {sample_id} is missing: {', '.join(missing)}.")
        evidence_urls = item.get("evidence_urls")
        if not isinstance(evidence_urls, list) or not evidence_urls:
            raise TrainingRightsGateError(f"Rights clearance for {sample_id} needs evidence_urls.")
        if any(not _valid_evidence_url(url) for url in evidence_urls):
            raise TrainingRightsGateError(f"Rights evidence URLs must be valid HTTPS URLs without credentials for {sample_id}.")
        if len(set(evidence_urls)) != len(evidence_urls):
            raise TrainingRightsGateError(f"Rights evidence URLs contain duplicates for {sample_id}.")
        try:
            raw = sample.read_bytes()
        except (AttributeError, OSError, TypeError) as exc:
            raise TrainingRightsGateError(f"Cannot read exact sample bytes for {sample_id}.") from exc
        if hashlib.sha256(raw).hexdigest() != digest:
            raise TrainingRightsGateError(f"Sample bytes changed after rights clearance for {sample_id}.")
        checked.append(sample_id)

    if len(by_sample) != len(checked):
        extras = sorted(set(by_sample) - set(checked))
        raise TrainingRightsGateError(f"Rights report contains clearances for samples outside this run: {extras[:5]}.")

    return {
        "status": "rights_evidence_receipts_match_exact_training_samples",
        "cleared_sample_count": len(checked),
        "sample_ids": checked,
        "legal_clearance_certified": False,
        "issuer_authenticity_verified": False,
        "note": (
            "The pipeline matched supplied rights evidence to the exact sample bytes and declared training scope. "
            "It did not authenticate the issuer or independently determine legal permission. "
            "An authorised rights holder or qualified reviewer must supply truthful evidence."
        ),
    }
