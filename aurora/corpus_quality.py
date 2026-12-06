"""Deterministic, content-minimizing quality audit for staged text corpora."""
from __future__ import annotations

import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def audit_text_corpus(manifest_path: str | Path, corpus_root: str | Path, *, context_bytes: int = 512) -> dict[str, Any]:
    if context_bytes < 1:
        raise ValueError("context_bytes must be positive")
    manifest_file = Path(manifest_path)
    root = Path(corpus_root).resolve()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    rows = manifest.get("samples") if isinstance(manifest, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("Corpus manifest must contain samples.")
    lengths: list[int] = []
    digests: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    total_bytes = 0
    invalid = 0
    invalid_metadata_sidecars = 0
    for row in rows:
        if not isinstance(row, dict):
            invalid += 1
            continue
        rel, source_id, split, expected = (row.get("path"), row.get("source_id"), row.get("split"), row.get("content_sha256"))
        if not all(isinstance(x, str) and x.strip() for x in (rel, source_id, split, expected)):
            invalid += 1
            continue
        path = (root / rel).resolve()
        if root not in path.parents or not path.is_file():
            invalid += 1
            continue
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected:
            invalid += 1
            continue
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            invalid += 1
            continue
        n = len(raw)
        lengths.append(n)
        total_bytes += n
        metadata_path = row.get("metadata_record_path")
        metadata_digest = row.get("metadata_record_sha256")
        if metadata_path is not None or metadata_digest is not None:
            if not isinstance(metadata_path, str) or not metadata_path.strip() or not isinstance(metadata_digest, str) or not metadata_digest.strip():
                invalid_metadata_sidecars += 1
            else:
                sidecar = (root / metadata_path).resolve()
                if root not in sidecar.parents or not sidecar.is_file():
                    invalid_metadata_sidecars += 1
                else:
                    sidecar_raw = sidecar.read_bytes()
                    if hashlib.sha256(sidecar_raw).hexdigest() != metadata_digest:
                        invalid_metadata_sidecars += 1
                    else:
                        try:
                            json.loads(sidecar_raw.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError):
                            invalid_metadata_sidecars += 1
        digests[digest] += 1
        sources[source_id] += 1
        splits[split] += 1
    if not lengths:
        raise ValueError("No valid, hash-matching UTF-8 samples were available for audit.")
    sorted_lengths = sorted(lengths)
    median_bytes = int(statistics.median(sorted_lengths))
    eligible_context = sum(n > context_bytes for n in lengths)
    duplicate_groups = sum(1 for count in digests.values() if count > 1)
    unique_sources = len(sources)
    split_counts = {name: splits.get(name, 0) for name in ("train", "validation", "test")}
    # A rough byte-token estimate is exact for the current UTF-8 byte tokenizer,
    # but does not claim all bytes are useful or unique learning signal.
    warnings = []
    if total_bytes < 10_000_000:
        warnings.append("Corpus is below 10 MB; a 70M-parameter run would be a small engineering experiment and likely overfit.")
    if eligible_context < 100:
        warnings.append("Fewer than 100 documents exceed the configured context length.")
    if unique_sources < 100:
        warnings.append("Fewer than 100 independent source entities are represented.")
    if duplicate_groups:
        warnings.append(f"{duplicate_groups} exact duplicate-content groups detected.")
    if invalid:
        warnings.append(f"{invalid} manifest entries failed path, hash, or UTF-8 checks.")
    if invalid_metadata_sidecars:
        warnings.append(f"{invalid_metadata_sidecars} structured metadata sidecars failed path or hash checks.")
    if any(split_counts[name] == 0 for name in ("train", "validation", "test")):
        warnings.append("One or more train/validation/test splits are empty.")
    return {
        "schema_version": 1,
        "status": "audit_completed" if invalid == 0 and invalid_metadata_sidecars == 0 else "audit_completed_with_invalid_rows",
        "corpus_samples_declared": len(rows),
        "valid_samples": len(lengths),
        "invalid_samples": invalid,
        "invalid_metadata_sidecars": invalid_metadata_sidecars,
        "unique_source_entities": unique_sources,
        "exact_duplicate_content_groups": duplicate_groups,
        "total_bytes": total_bytes,
        "estimated_byte_tokens": total_bytes,
        "context_bytes": context_bytes,
        "documents_longer_than_context": eligible_context,
        "document_bytes": {
            "min": min(lengths),
            "median": median_bytes,
            "max": max(lengths),
            "mean": round(total_bytes / len(lengths), 2),
        },
        "split_sample_counts": split_counts,
        "top_source_entity_sample_counts": dict(sources.most_common(10)),
        "training_suitability": "blocked_integrity_errors" if invalid or invalid_metadata_sidecars else ("small_engineering_experiment_only" if total_bytes < 10_000_000 or eligible_context < 100 else "candidate_for_further_benchmarking"),
        "warnings": warnings,
        "training_started": False,
        "weights_updated": False,
        "note": "This is a structural and volume audit, not a factuality, privacy, rights, or learning-quality certification."
    }
