"""Rights-gated, deterministic training-mixture preparation.

This module creates a plain-text training corpus only from explicitly reviewed
registered sources. It never consumes validation/test splits or approves data.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from aurora.dataset_registry import list_registered_datasets
from aurora.dataset_review import latest_dataset_reviews


class DatasetMixtureError(ValueError):
    """Raised when a training mixture would violate its preparation contract."""


def _read_json(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetMixtureError(f"Cannot read JSON file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DatasetMixtureError(f"Expected a JSON object in {path}.")
    return value


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise DatasetMixtureError(f"Cannot read manifest {path}: {exc}") from exc
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetMixtureError(f"Invalid JSONL at {path}:{line_no}.") from exc
        if not isinstance(row, dict):
            raise DatasetMixtureError(f"Manifest row {line_no} must be an object.")
        rows.append(row)
    return rows


def _allocate_quotas(capacities: dict[str, int], weights: dict[str, float], target: int) -> dict[str, int]:
    if target <= 0 or target > sum(capacities.values()):
        raise DatasetMixtureError("target_documents must be positive and no larger than selected unique documents.")
    quotas = {key: 0 for key in capacities}
    remaining = target
    active = {key for key, cap in capacities.items() if cap > 0}
    while remaining and active:
        total_weight = sum(weights[key] for key in active)
        exact = {key: remaining * weights[key] / total_weight for key in active}
        progressed = 0
        for key in sorted(active):
            add = min(capacities[key] - quotas[key], int(exact[key]))
            if add:
                quotas[key] += add
                remaining -= add
                progressed += add
        active = {key for key in active if quotas[key] < capacities[key]}
        if remaining and active:
            ranked = sorted(active, key=lambda key: (-(exact.get(key, 0.0) % 1), key))
            for key in ranked:
                if not remaining:
                    break
                quotas[key] += 1
                remaining -= 1
                progressed += 1
                if quotas[key] >= capacities[key]:
                    active.discard(key)
        if progressed == 0:
            raise DatasetMixtureError("Could not allocate requested mixture within source capacities.")
    if remaining:
        raise DatasetMixtureError("Selected datasets cannot satisfy target_documents.")
    return quotas


def build_training_mixture(
    registry_path: str | Path,
    train_manifest_path: str | Path,
    quality_report_path: str | Path,
    review_ledger_path: str | Path,
    mixture_config_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Build a weighted, deterministic train-only corpus with provenance."""
    registry_rows = list_registered_datasets(registry_path)
    registry = {row["sha256"]: row for row in registry_rows}
    reviews = latest_dataset_reviews(review_ledger_path)
    config = _read_json(mixture_config_path)
    if config.get("schema_version") != 1:
        raise DatasetMixtureError("Mixture config schema_version must be 1.")
    raw_weights = config.get("dataset_weights")
    if not isinstance(raw_weights, dict) or not raw_weights:
        raise DatasetMixtureError("dataset_weights must map registered source SHA-256 values to positive weights.")
    weights: dict[str, float] = {}
    for source_hash, weight in raw_weights.items():
        if not isinstance(source_hash, str) or source_hash not in registry:
            raise DatasetMixtureError(f"Mixture references unknown registry source: {source_hash!r}.")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight <= 0:
            raise DatasetMixtureError(f"Weight for {source_hash} must be a positive number.")
        weights[source_hash] = float(weight)
        if registry[source_hash].get("split") != "train":
            raise DatasetMixtureError(f"Source {source_hash} is not assigned to the train split.")
        source_path = Path(registry[source_hash]["dataset_path"])
        try:
            current_source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise DatasetMixtureError(f"Cannot re-read registered source {source_path}: {exc}") from exc
        if current_source_hash != source_hash:
            raise DatasetMixtureError(
                f"Registered source changed after review: {source_path}. Re-audit, re-register, and review the new hash."
            )
        review = reviews.get(source_hash)
        if not review or review.get("decision") != "approved":
            raise DatasetMixtureError(
                f"Source {source_hash} is not approved for foundation_pretraining in the human-review ledger."
            )
        if review.get("scope") != "foundation_pretraining":
            raise DatasetMixtureError(f"Source {source_hash} has an incompatible review scope.")

    rows = _read_jsonl(train_manifest_path)
    selected: dict[str, list[dict[str, Any]]] = {key: [] for key in weights}
    seen_hashes: set[str] = set()
    for row in rows:
        if row.get("split") != "train":
            raise DatasetMixtureError("Training manifest contains a non-train document.")
        source_hash = row.get("dataset_sha256")
        if source_hash not in registry:
            raise DatasetMixtureError(f"Document references unknown source hash {source_hash!r}.")
        if source_hash not in weights:
            continue
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            raise DatasetMixtureError("Training manifest contains an empty or invalid document.")
        actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if actual != row.get("content_sha256"):
            raise DatasetMixtureError(f"Document content hash mismatch for {row.get('document_id')}.")
        if actual in seen_hashes:
            raise DatasetMixtureError("Exact duplicate document detected in the selected training mixture.")
        seen_hashes.add(actual)
        selected[source_hash].append(row)

    for source_hash in weights:
        if not selected[source_hash]:
            raise DatasetMixtureError(f"Selected source {source_hash} has no documents in the curated train manifest.")

    quality = _read_json(quality_report_path)
    if quality.get("training_eligibility_granted") is not False:
        raise DatasetMixtureError("Quality report must not claim training eligibility.")
    quality_by_id = {
        row.get("document_id"): row
        for row in quality.get("documents", [])
        if isinstance(row, dict)
    }
    quality_missing = [
        row.get("document_id")
        for docs in selected.values() for row in docs
        if row.get("document_id") not in quality_by_id
    ]
    if quality_missing:
        raise DatasetMixtureError(f"Quality report is missing {len(quality_missing)} selected documents.")

    capacities = {key: len(docs) for key, docs in selected.items()}
    target = config.get("target_documents", sum(capacities.values()))
    if isinstance(target, bool) or not isinstance(target, int):
        raise DatasetMixtureError("target_documents must be an integer.")
    quotas = _allocate_quotas(capacities, weights, target)
    seed = config.get("seed", 17)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise DatasetMixtureError("seed must be an integer.")

    rng = random.Random(seed)
    sampled: dict[str, list[dict[str, Any]]] = {}
    for source_hash, docs in selected.items():
        pool = list(docs)
        rng.shuffle(pool)
        sampled[source_hash] = pool[:quotas[source_hash]]

    # Interleave source queues using normalised positions, making order stable.
    schedule: list[tuple[float, str, int, dict[str, Any]]] = []
    for source_hash, docs in sampled.items():
        count = len(docs)
        for index, row in enumerate(docs):
            schedule.append(((index + 0.5) / count, source_hash, index, row))
    schedule.sort(key=lambda item: (item[0], item[1], item[2]))
    chosen = [item[3] for item in schedule]

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    text_path = destination / "train-mixture.txt"
    manifest_path = destination / "train-mixture.manifest.jsonl"
    with text_path.open("w", encoding="utf-8") as handle:
        for row in chosen:
            handle.write(row["text"] + "\n\n")
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in chosen:
            enriched = dict(row)
            enriched["mixture_weight"] = weights[row["dataset_sha256"]]
            enriched["quality_review"] = quality_by_id[row["document_id"]]["analysis"]
            enriched["training_eligibility"] = "human_source_review_attested_quality_not_certified"
            handle.write(json.dumps(enriched, ensure_ascii=False, sort_keys=True) + "\n")

    source_summary = []
    for source_hash in sorted(weights):
        source = registry[source_hash]
        source_summary.append({
            "dataset_sha256": source_hash,
            "dataset_name": source.get("dataset_name"),
            "weight": weights[source_hash],
            "available_documents": capacities[source_hash],
            "selected_documents": quotas[source_hash],
            "review_decision": reviews[source_hash]["decision"],
            "reviewer": reviews[source_hash]["reviewer"],
            "provenance": source.get("provenance", {}),
            "intended_use": source.get("intended_use"),
        })
    report = {
        "schema_version": 1,
        "pipeline": "aurora_dataset_mixture_v1",
        "status": "prepared_not_trained",
        "seed": seed,
        "target_documents": target,
        "selected_document_count": len(chosen),
        "source_count": len(source_summary),
        "quality_flag_counts": dict(Counter(
            flag
            for row in chosen
            for flag in quality_by_id[row["document_id"]]["analysis"].get("quality_flags", [])
        )),
        "sources": source_summary,
        "outputs": {
            "training_text": str(text_path),
            "training_text_sha256": hashlib.sha256(text_path.read_bytes()).hexdigest(),
            "training_manifest": str(manifest_path),
            "training_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        },
        "safeguards": {
            "split_used": "train_only",
            "validation_or_test_consumed": False,
            "rights_gate": "latest explicit human review decision required per selected source",
            "quality_flags": "reported, not silently discarded or treated as truth",
            "sampling": "without replacement; no implicit oversampling",
            "model_training_started": False,
        },
        "limitations": [
            "A review-ledger approval is a human operator attestation, not legal certification.",
            "Quality labels are heuristic triage signals, not factual, safety, or privacy approval.",
            "Exact-hash checks do not detect paraphrase or semantic leakage.",
            "The prepared corpus is not a trained checkpoint and does not demonstrate model capability.",
        ],
    }
    report_path = destination / "mixture-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["outputs"]["report"] = str(report_path)
    return report
