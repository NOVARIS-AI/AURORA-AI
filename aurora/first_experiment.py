"""Verify a reviewed training mixture and optionally launch the first real run."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from aurora.config import ModelConfig, load_training_config
from aurora.dataset_registry import list_registered_datasets
from aurora.dataset_review import latest_dataset_reviews
from scripts.prepare_training import prepare_training_report
from aurora.learning_gate import LearningGateError, verify_learning_gate_approval


class FirstExperimentError(ValueError):
    """Raised when the first foundation experiment is not ready."""


def _read_json(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FirstExperimentError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise FirstExperimentError(f"Expected a JSON object in {path}.")
    return value


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise FirstExperimentError(f"Cannot read artifact {path}: {exc}") from exc


def verify_reviewed_mixture(
    mixture_report_path: str | Path,
    registry_path: str | Path,
    review_ledger_path: str | Path,
) -> dict[str, Any]:
    """Revalidate mixture artifacts, train split, source hashes and approvals."""
    report_path = Path(mixture_report_path)
    report = _read_json(report_path)
    if report.get("schema_version") != 1 or report.get("pipeline") != "aurora_dataset_mixture_v1":
        raise FirstExperimentError("Unsupported or invalid AURORA mixture report.")
    if report.get("status") != "prepared_not_trained":
        raise FirstExperimentError("Mixture report is not marked prepared_not_trained.")
    safeguards = report.get("safeguards", {})
    if safeguards.get("split_used") != "train_only" or safeguards.get("validation_or_test_consumed") is not False:
        raise FirstExperimentError("Mixture report does not prove train-only preparation.")
    if safeguards.get("model_training_started") is not False:
        raise FirstExperimentError("Mixture report has an unexpected training status.")

    outputs = report.get("outputs", {})
    text_path = Path(outputs.get("training_text", ""))
    manifest_path = Path(outputs.get("training_manifest", ""))
    if not text_path.is_file() or not manifest_path.is_file():
        raise FirstExperimentError("Mixture text or provenance manifest is missing.")
    text_hash = _sha256(text_path)
    manifest_hash = _sha256(manifest_path)
    if text_hash != outputs.get("training_text_sha256"):
        raise FirstExperimentError("Training mixture text hash does not match its report.")
    if manifest_hash != outputs.get("training_manifest_sha256"):
        raise FirstExperimentError("Training mixture manifest hash does not match its report.")

    registry_rows = list_registered_datasets(registry_path)
    registry = {row.get("sha256"): row for row in registry_rows}
    reviews = latest_dataset_reviews(review_ledger_path)
    sources = report.get("sources")
    if not isinstance(sources, list) or not sources:
        raise FirstExperimentError("Mixture report contains no source records.")

    source_names: list[str] = []
    license_names: list[str] = []
    permission_bases: list[str] = []
    selected_hashes: set[str] = set()
    for item in sources:
        if not isinstance(item, dict):
            raise FirstExperimentError("Mixture source summary contains an invalid record.")
        digest = item.get("dataset_sha256")
        registered = registry.get(digest)
        if not registered:
            raise FirstExperimentError(f"Mixture source {digest!r} is no longer registered.")
        if registered.get("split") != "train":
            raise FirstExperimentError(f"Mixture source {digest} is not assigned to train.")
        if _sha256(Path(registered["dataset_path"])) != digest:
            raise FirstExperimentError(f"Registered source {digest} changed after review.")
        review = reviews.get(digest)
        if not review or review.get("decision") != "approved":
            raise FirstExperimentError(f"Mixture source {digest} lacks a current approval.")
        provenance = registered.get("provenance", {})
        if not provenance.get("fields_complete"):
            raise FirstExperimentError(f"Mixture source {digest} has incomplete provenance.")
        source = str(provenance.get("source", "")).strip()
        licence = str(provenance.get("license", "")).strip()
        permission = str(provenance.get("permission_basis", "")).strip()
        if not all((source, licence, permission)):
            raise FirstExperimentError(f"Mixture source {digest} has missing provenance details.")
        source_names.append(source)
        license_names.append(licence)
        permission_bases.append(permission)
        selected_hashes.add(digest)

    manifest_rows = []
    try:
        for line_number, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise FirstExperimentError(f"Invalid mixture manifest row {line_number}.")
            if row.get("split") != "train" or row.get("dataset_sha256") not in selected_hashes:
                raise FirstExperimentError(f"Unexpected split or source in mixture manifest row {line_number}.")
            manifest_rows.append(row)
    except (OSError, json.JSONDecodeError) as exc:
        raise FirstExperimentError(f"Cannot validate mixture manifest: {exc}") from exc
    if len(manifest_rows) != report.get("selected_document_count"):
        raise FirstExperimentError("Mixture document count does not match its report.")
    if not manifest_rows:
        raise FirstExperimentError("Training mixture contains no documents.")

    return {
        "report": report,
        "training_text_path": text_path,
        "training_text_sha256": text_hash,
        "training_manifest_path": manifest_path,
        "source": " | ".join(sorted(set(source_names))),
        "license": "Multiple source licences recorded per dataset in the mixture manifest: " + " | ".join(sorted(set(license_names))),
        "permission": "Source-specific permission bases were reviewed and recorded per dataset: " + " | ".join(sorted(set(permission_bases))),
        "verified_source_count": len(selected_hashes),
        "verified_document_count": len(manifest_rows),
    }


def prepare_first_experiment(
    mixture_report_path: str | Path,
    registry_path: str | Path,
    review_ledger_path: str | Path,
    config_path: str | Path,
    *,
    test_data_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run mechanical preflight after verifying all source approvals."""
    verified = verify_reviewed_mixture(mixture_report_path, registry_path, review_ledger_path)
    config_values = load_training_config(config_path)
    config = ModelConfig.from_dict(config_values)
    training_path = verified["training_text_path"]
    test_hash: str | None = None
    if test_data_path is not None:
        test_path = Path(test_data_path)
        test_hash = _sha256(test_path)
        if test_hash == verified["training_text_sha256"]:
            raise FirstExperimentError("Test corpus exactly matches the training mixture.")
        test_sources = [
            row for row in list_registered_datasets(registry_path)
            if row.get("sha256") == test_hash
        ]
        if len(test_sources) != 1 or test_sources[0].get("split") != "test":
            raise FirstExperimentError(
                "Independent test corpus must be registered exactly once under the test split."
            )
        if _sha256(Path(test_sources[0]["dataset_path"])) != test_hash:
            raise FirstExperimentError("Registered independent test source changed after registration.")
        if len(test_path.read_bytes()) <= config.block_size + 1:
            raise FirstExperimentError("Independent test corpus is too short for the configured context window.")

    preflight = prepare_training_report(
        training_path,
        config_path=config_path,
        source=verified["source"],
        license_name=verified["license"],
        permission_basis=verified["permission"],
        rights_review_confirmed=True,
    )
    if preflight["status"] != "ready_for_training_experiment":
        raise FirstExperimentError("Training preflight is blocked: " + "; ".join(preflight["blocking_reasons"]))
    return {
        "schema_version": 1,
        "status": "ready_for_training_experiment",
        "training_started": False,
        "mixture_report": str(mixture_report_path),
        "training_data_sha256": verified["training_text_sha256"],
        "training_data_path": str(training_path),
        "training_manifest_path": str(verified["training_manifest_path"]),
        "training_manifest_sha256": _sha256(verified["training_manifest_path"]),
        "training_config": config_values,
        "verified_source_count": verified["verified_source_count"],
        "verified_document_count": verified["verified_document_count"],
        "independent_test_data_sha256": test_hash,
        "model_config": config.to_dict(),
        "preflight": preflight,
        "limitations": [
            "Source approvals are human operator attestations, not independent legal certification.",
            "The launcher verifies hashes and metadata but does not assess factual quality, privacy, safety, or semantic leakage.",
            "A successful short training run is an engineering baseline, not evidence of general intelligence.",
        ],
    }


def launch_first_experiment(
    readiness: dict[str, Any],
    *,
    config_path: str | Path,
    test_data_path: str | Path,
    checkpoint_path: str | Path,
    experiment_path: str | Path,
    aaia_gate_report_path: str | Path | None = None,
    steps: int | None = None,
) -> dict[str, Any]:
    """Launch training only after an explicit caller opt-in and independent test set."""
    if readiness.get("status") != "ready_for_training_experiment" or readiness.get("training_started") is not False:
        raise FirstExperimentError("A successful, unlaunched readiness report is required.")
    if not readiness.get("independent_test_data_sha256"):
        raise FirstExperimentError("An independent test corpus is required before launching the first experiment.")
    test_path = Path(test_data_path)
    if _sha256(test_path) != readiness["independent_test_data_sha256"]:
        raise FirstExperimentError("Independent test corpus changed after preflight.")
    training_path = Path(readiness["training_data_path"])
    if _sha256(training_path) != readiness["training_data_sha256"]:
        raise FirstExperimentError("Training mixture changed after preflight.")
    manifest_path = Path(readiness["training_manifest_path"])
    if _sha256(manifest_path) != readiness["training_manifest_sha256"]:
        raise FirstExperimentError("Training mixture manifest changed after preflight.")
    if load_training_config(config_path) != readiness["training_config"]:
        raise FirstExperimentError("Training configuration changed after preflight.")
    if steps is not None and steps < 1:
        raise FirstExperimentError("Training steps must be positive.")
    if aaia_gate_report_path is None:
        raise FirstExperimentError("An AAIA learning-gate report is required before training.")
    try:
        verify_learning_gate_approval(
            str(aaia_gate_report_path),
            kind="traditional_training_data",
            content_sha256=readiness["training_data_sha256"],
        )
    except LearningGateError as exc:
        raise FirstExperimentError(str(exc)) from exc

    train_command = [
        sys.executable, "scripts/train.py",
        "--config", str(config_path),
        "--data", readiness["training_data_path"],
        "--aaia-gate-report", str(aaia_gate_report_path),
        "--data-source", readiness["preflight"]["dataset_audit"]["provenance"]["source"],
        "--data-license", readiness["preflight"]["dataset_audit"]["provenance"]["license"],
        "--data-permission", readiness["preflight"]["dataset_audit"]["provenance"]["permission_basis"],
        "--require-complete-provenance",
        "--checkpoint", str(checkpoint_path),
        "--experiment", str(experiment_path),
    ]
    if steps is not None:
        train_command.extend(["--steps", str(steps)])
    subprocess.run(train_command, check=True)

    evaluate_command = [
        sys.executable, "scripts/evaluate.py",
        "--checkpoint", str(checkpoint_path),
        "--data", str(test_path),
    ]
    subprocess.run(evaluate_command, check=True)
    return {
        "status": "training_and_independent_evaluation_completed",
        "training_started": True,
        "checkpoint_path": str(checkpoint_path),
        "experiment_path": str(experiment_path),
        "test_data_sha256": readiness["independent_test_data_sha256"],
    }
