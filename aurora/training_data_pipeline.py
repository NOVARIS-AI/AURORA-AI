"""Rights-gated, reproducible text dataset preparation for AURORA.

This stage consumes an already rights-screened training manifest. It never grants
rights, changes truth labels, or launches training. Exact duplicates are retained
in an audit ledger; only one copy enters the prepared dataset. Near-duplicates are
reported as review signals and are never silently discarded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from aurora.text_pretraining import load_corpus
from aurora.training_rights_gate import verify_training_rights


class DataPipelineError(ValueError):
    """Raised when a dataset cannot be prepared reproducibly and safely."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(text: str) -> str:
    return " ".join(text.casefold().split())


def _simhash(text: str) -> int:
    # Deterministic 64-bit token-shingle SimHash. Used only to flag review candidates.
    tokens = _canonical(text).split()
    shingles = [" ".join(tokens[i:i + 3]) for i in range(max(1, len(tokens) - 2))]
    vector = [0] * 64
    for shingle in shingles:
        value = int(_sha256(shingle.encode("utf-8"))[:16], 16)
        for bit in range(64):
            vector[bit] += 1 if value & (1 << bit) else -1
    return sum((1 << bit) for bit, score in enumerate(vector) if score >= 0)


def _distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataPipelineError(f"Cannot read JSON file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DataPipelineError(f"Expected a JSON object in {path}.")
    return value


def prepare_foundation_dataset(
    *,
    manifest_path: str | Path,
    corpus_root: str | Path,
    rights_report_path: str | Path,
    tokenizer_model_path: str | Path,
    output_dir: str | Path,
    mixture_config_path: str | Path | None = None,
    evaluation_fingerprints_path: str | Path | None = None,
    near_duplicate_distance: int = 3,
) -> dict[str, Any]:
    """Validate, tokenize, audit and fingerprint an existing cleared candidate corpus."""
    if not 0 <= near_duplicate_distance <= 3:
        raise DataPipelineError("near_duplicate_distance must be between 0 and 3.")

    manifest_path, root = Path(manifest_path), Path(corpus_root).resolve()
    samples, _ = load_corpus(manifest_path, root)
    rights = verify_training_rights(samples, rights_report_path)
    source_manifest = _load_json(manifest_path)
    rows = source_manifest["samples"]
    row_by_id = {row["sample_id"]: row for row in rows}

    mixture = _load_json(Path(mixture_config_path)) if mixture_config_path else {
        "schema_version": 1, "language_weights": {}, "source_weights": {}
    }
    if mixture.get("schema_version", 1) != 1:
        raise DataPipelineError("Unsupported data-mixture configuration schema.")
    for field in ("language_weights", "source_weights", "lane_weights", "modality_weights"):
        values = mixture.get(field, {})
        if not isinstance(values, dict):
            raise DataPipelineError(f"Mixture {field} must be an object.")
        for key, weight in values.items():
            if not isinstance(key, str) or not key.strip() or isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(float(weight)) or weight <= 0:
                raise DataPipelineError(f"Invalid positive weight for {field}.{key}.")

    eval_hashes: set[str] = set()
    if evaluation_fingerprints_path:
        payload = _load_json(Path(evaluation_fingerprints_path))
        values = payload.get("sha256", [])
        if not isinstance(values, list) or any(not isinstance(v, str) or re.fullmatch(r"[0-9a-f]{64}", v) is None for v in values):
            raise DataPipelineError("Evaluation fingerprints must contain a sha256 list of 64-character hashes.")
        eval_hashes = set(values)

    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise DataPipelineError("Install tokenizer support: pip install -e '.[tokenization]'") from exc
    tokenizer_path = Path(tokenizer_model_path)
    if not tokenizer_path.is_file():
        raise DataPipelineError(f"Tokenizer model does not exist: {tokenizer_path}.")
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    tokenizer_sha = _sha256(tokenizer_path.read_bytes())

    output = Path(output_dir).resolve()
    if output == root or root in output.parents:
        raise DataPipelineError("Output directory must not be inside the source corpus root.")
    output.mkdir(parents=True, exist_ok=True)

    exact_seen: dict[str, str] = {}
    canonical_seen: dict[str, str] = {}
    split_by_fingerprint: dict[str, str] = {}
    simhash_buckets: dict[tuple[int, int], set[tuple[int, str]]] = defaultdict(set)
    duplicates: list[dict[str, Any]] = []
    contamination: list[dict[str, Any]] = []
    near_duplicates: list[dict[str, Any]] = []
    prepared: list[dict[str, Any]] = []
    language_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    token_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    source_splits: dict[str, set[str]] = defaultdict(set)

    for sample in sorted(samples, key=lambda item: item.sample_id):
        row = row_by_id[sample.sample_id]
        raw = sample.path.read_bytes()
        text = raw.decode("utf-8")
        digest = _sha256(raw)
        normalized_hash = _sha256(_canonical(text).encode("utf-8"))
        if digest in eval_hashes or normalized_hash in eval_hashes:
            contamination.append({"sample_id": sample.sample_id, "source_id": sample.source_id, "sha256": digest, "reason": "evaluation_fingerprint_match"})
            continue
        if digest in exact_seen:
            previous_id = exact_seen[digest]
            duplicates.append({"sample_id": sample.sample_id, "duplicate_of": previous_id, "sha256": digest, "source_id": sample.source_id})
            if split_by_fingerprint[digest] != sample.split:
                contamination.append({"sample_id": sample.sample_id, "duplicate_of": previous_id, "sha256": digest, "reason": "exact_duplicate_crosses_dataset_splits"})
            continue
        if normalized_hash in canonical_seen:
            previous_id = canonical_seen[normalized_hash]
            duplicates.append({"sample_id": sample.sample_id, "duplicate_of": previous_id, "sha256": digest, "reason": "normalized_exact_duplicate", "source_id": sample.source_id})
            if split_by_fingerprint[normalized_hash] != sample.split:
                contamination.append({"sample_id": sample.sample_id, "duplicate_of": previous_id, "sha256": digest, "reason": "normalized_duplicate_crosses_dataset_splits"})
            continue

        signature = _simhash(text)
        # Four 16-bit bands find every candidate within three Hamming bits.
        candidates: set[tuple[int, str]] = set()
        for band in range(4):
            candidates.update(simhash_buckets[(band, (signature >> (band * 16)) & 0xFFFF)])
        for previous_signature, previous_id in sorted(candidates, key=lambda item: item[1]):
            distance = _distance(signature, previous_signature)
            if distance <= near_duplicate_distance:
                near_duplicates.append({"sample_id": sample.sample_id, "possible_duplicate_of": previous_id, "simhash_hamming_distance": distance, "action": "flag_only_keep_for_review"})
                break
        for band in range(4):
            simhash_buckets[(band, (signature >> (band * 16)) & 0xFFFF)].add((signature, sample.sample_id))
        exact_seen[digest] = sample.sample_id
        split_by_fingerprint[digest] = sample.split
        canonical_seen[normalized_hash] = sample.sample_id
        split_by_fingerprint[normalized_hash] = sample.split

        language = row.get("language") or row.get("language_code") or "und"
        if not isinstance(language, str) or not language.strip():
            language = "und"
        source = row.get("source") or row.get("provider") or sample.source_id
        token_count = len(tokenizer.encode(text, out_type=int))
        if token_count < 1:
            raise DataPipelineError(f"Tokenizer returned no tokens for {sample.sample_id}.")
        destination = output / "documents" / f"{sample.sample_id}.txt"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sample.path, destination)
        prepared.append({
            **row,
            "path": destination.relative_to(output).as_posix(),
            "language": language,
            "token_count": token_count,
            "source": source,
            "content_sha256": digest,
            "original_path": row["path"],
        })
        language_counts[language] += 1
        source_counts[str(source)] += 1
        token_counts[language] += token_count
        split_counts[sample.split] += 1
        source_splits[sample.source_id].add(sample.split)

    if contamination:
        (output / "contamination-report.json").write_text(
            json.dumps(contamination, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        raise DataPipelineError(
            f"Evaluation contamination detected in {len(contamination)} samples. "
            "No training manifest was emitted; inspect contamination-report.json."
        )
    leakage = {source: sorted(splits) for source, splits in source_splits.items() if len(splits) > 1}
    if leakage:
        raise DataPipelineError(f"Source leakage across splits: {dict(list(leakage.items())[:5])}.")

    language_weights = mixture.get("language_weights", {})
    source_weights = mixture.get("source_weights", {})
    lane_weights = mixture.get("lane_weights", {})
    modality_weights = mixture.get("modality_weights", {})
    auto_balance = mixture.get("auto_balance", [])
    balance_power = mixture.get("balance_power", 0.5)
    valid_dimensions = {"lane", "modality", "language", "source"}
    if not isinstance(auto_balance, list) or any(item not in valid_dimensions for item in auto_balance):
        raise DataPipelineError("auto_balance must contain only lane, modality, language and source.")
    if isinstance(balance_power, bool) or not isinstance(balance_power, (int, float)) or not math.isfinite(float(balance_power)) or not 0 <= balance_power <= 1:
        raise DataPipelineError("balance_power must be finite and between 0 and 1.")
    dimension_values = {
        "lane": [str(row.get("lane", "unclassified")) for row in prepared],
        "modality": [str(row.get("modality", "text")) for row in prepared],
        "language": [row["language"] for row in prepared],
        "source": [str(row["source"]) for row in prepared],
    }
    dimension_counts = {name: Counter(values) for name, values in dimension_values.items()}
    auto_factors: dict[str, dict[str, float]] = {}
    for dimension in auto_balance:
        counts = dimension_counts[dimension]
        largest = max(counts.values(), default=1)
        auto_factors[dimension] = {
            key: (largest / count) ** float(balance_power)
            for key, count in counts.items() if count > 0
        }
    # Inverse-frequency square-root balancing is the default recommended mode.
    # It reduces domination by large groups without forcing exact equal shares.
    for row in prepared:
        keys = {
            "language": row["language"],
            "source": str(row["source"]),
            "lane": str(row.get("lane", "unclassified")),
            "modality": str(row.get("modality", "text")),
        }
        explicit = (
            float(language_weights.get(keys["language"], 1.0))
            * float(source_weights.get(keys["source"], 1.0))
            * float(lane_weights.get(keys["lane"], 1.0))
            * float(modality_weights.get(keys["modality"], 1.0))
        )
        automatic = math.prod(auto_factors.get(dimension, {}).get(keys[dimension], 1.0) for dimension in auto_balance)
        row["sampling_weight"] = explicit * automatic

    language_weight_totals: Counter[str] = Counter()
    source_weight_totals: Counter[str] = Counter()
    for row in prepared:
        language_weight_totals[row["language"]] += row["sampling_weight"]
        source_weight_totals[str(row["source"])] += row["sampling_weight"]
    total_weight = sum(language_weight_totals.values())
    mixture_simulation = {
        "status": "simulated_expected_sampling_distribution",
        "sampling_units": "documents",
        "language_share": {key: value / total_weight for key, value in sorted(language_weight_totals.items())} if total_weight else {},
        "source_share": {key: value / total_weight for key, value in sorted(source_weight_totals.items())} if total_weight else {},
        "note": "Mathematical expectation from declared per-document weights; not an observed training mixture. The current trainer does not yet apply these weights.",
    }

    tokenizer_digest = tokenizer_sha
    fingerprint_payload = {
        "schema_version": 1,
        "source_manifest_sha256": _sha256(manifest_path.read_bytes()),
        "rights_report_sha256": _sha256(Path(rights_report_path).read_bytes()),
        "tokenizer_sha256": tokenizer_digest,
        "mixture_config": mixture,
        "evaluation_fingerprints_sha256": sorted(eval_hashes),
        "samples": sorted(
            [{"sample_id": r["sample_id"], "source_id": r["source_id"], "sha256": r["content_sha256"], "split": r["split"], "language": r["language"], "sampling_weight": r["sampling_weight"]} for r in prepared],
            key=lambda x: x["sample_id"],
        ),
    }
    dataset_fingerprint = _sha256(json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    rights_payload = _load_json(Path(rights_report_path))
    source_clearances = rights_payload.get("clearances")
    if not isinstance(source_clearances, list):
        raise DataPipelineError("Verified rights receipt is missing its clearances list.")
    prepared_ids = {row["sample_id"] for row in prepared}
    scoped_clearances = [
        item for item in source_clearances
        if isinstance(item, dict) and item.get("sample_id") in prepared_ids
    ]
    if {item.get("sample_id") for item in scoped_clearances} != prepared_ids:
        raise DataPipelineError("Cannot derive an exact-sample rights receipt for the prepared dataset.")
    scoped_rights_payload = {
        **rights_payload,
        "clearances": scoped_clearances,
        "derived_from_receipt_sha256": _sha256(Path(rights_report_path).read_bytes()),
        "derivation_note": "Exact subset of externally supplied clearances for samples retained in this prepared dataset. No new rights approval or legal determination was created.",
    }

    output_manifest = {
        "schema_version": 1,
        "purpose": "aurora_text_model_training",
        "corpus_status": source_manifest["corpus_status"],
        "dataset_fingerprint": dataset_fingerprint,
        "tokenizer_sha256": tokenizer_digest,
        "mixture_config": mixture,
        "samples": prepared,
        "preparation_note": "Prepared data only. Rights status is inherited from the exact external receipt; this pipeline does not grant rights. Near-duplicate flags are advisory. Sampling weights are consumed by the native byte-level trainer from samples[].sampling_weight.",
    }
    report = {
        "schema_version": 1,
        "status": "prepared" if prepared else "empty_after_screening",
        "dataset_fingerprint": dataset_fingerprint,
        "input_samples": len(samples),
        "prepared_samples": len(prepared),
        "exact_duplicates": len(duplicates),
        "near_duplicate_flags": len(near_duplicates),
        "contamination_matches": len(contamination),
        "language_document_counts": dict(sorted(language_counts.items())),
        "language_token_counts": dict(sorted(token_counts.items())),
        "simulated_language_sampling_share": mixture_simulation["language_share"],
        "simulated_source_sampling_share": mixture_simulation["source_share"],
        "weighted_sampling_enabled": True,
        "weight_dimensions": ["lane", "modality", "language", "source"],
        "auto_balanced_dimensions": auto_balance,
        "balance_power": float(balance_power),
        "auto_balanced_dimensions": auto_balance,
        "balance_power": float(balance_power),
        "source_document_counts": dict(sorted(source_counts.items())),
        "split_document_counts": dict(sorted(split_counts.items())),
        "tokenizer_sha256": tokenizer_digest,
        "rights_receipt": rights,
        "training_started": False,
        "weights_changed": False,
        "note": "Language is read from explicit source metadata; und means unknown. No geographic or language identity is inferred. Sampling weights are written per document and consumed by the native byte-level trainer; realized proportions depend on the actual training draw.",
    }
    (output / "dataset-manifest.json").write_text(json.dumps(output_manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (output / "training-rights-receipt.json").write_text(json.dumps(scoped_rights_payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (output / "dataset-fingerprint.json").write_text(json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (output / "mixture-simulation.json").write_text(json.dumps(mixture_simulation, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (output / "duplicate-ledger.json").write_text(json.dumps(duplicates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "near-duplicate-review.json").write_text(json.dumps(near_duplicates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "contamination-report.json").write_text(json.dumps(contamination, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "preparation-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--corpus-root", required=True)
    parser.add_argument("--rights-report", required=True)
    parser.add_argument("--tokenizer-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mixture-config")
    parser.add_argument("--evaluation-fingerprints")
    parser.add_argument("--near-duplicate-distance", type=int, default=3)
    args = parser.parse_args()
    result = prepare_foundation_dataset(
        manifest_path=args.manifest, corpus_root=args.corpus_root,
        rights_report_path=args.rights_report, tokenizer_model_path=args.tokenizer_model,
        output_dir=args.output_dir, mixture_config_path=args.mixture_config,
        evaluation_fingerprints_path=args.evaluation_fingerprints,
        near_duplicate_distance=args.near_duplicate_distance,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
