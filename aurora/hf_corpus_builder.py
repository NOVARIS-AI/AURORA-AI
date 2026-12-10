"""Stream a unified Text + Code candidate corpus from Hugging Face.

This builder creates an auditable candidate pack only. Dataset-card licence
metadata is recorded as a claim, never treated as legal clearance. Every row
remains unapproved until a human-reviewed, exact-hash rights receipt exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class HFCorpusBuildError(ValueError):
    """Raised for invalid corpus-build configuration or unsafe output."""


def _safe_id(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-._")
    return value[:100] or "source"


def _extract_text(row: Any, fields: list[str]) -> str | None:
    if not isinstance(row, dict):
        return None
    for field in fields:
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list) and value and all(isinstance(item, str) for item in value):
            joined = "\n".join(item.strip() for item in value if item.strip())
            if joined:
                return joined
    return None


def _membership(source: dict[str, Any], repo_id: str, lane: str, index: int) -> dict[str, Any]:
    claim = source.get("license_claim")
    return {
        "source_id": repo_id,
        "dataset_revision": source.get("revision"),
        "split": source.get("split", "train"),
        "record_index": index,
        "lane": lane,
        "license_claim": claim,
        "license_claim_origin": "config_operator_supplied" if claim else "not_supplied",
        "upstream_dataset_card": f"https://huggingface.co/datasets/{repo_id}",
    }


def build_hf_candidate_corpus(
    config_path: str | Path,
    output_dir: str | Path,
    *,
    max_documents_per_source: int | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Stream configured HF datasets into one deduplicated, provenance-rich candidate pack."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise HFCorpusBuildError("Install corpus dependencies: pip install -e '.[corpus]'.") from exc

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise HFCorpusBuildError("Unsupported HF corpus build config schema.")
    sources = config.get("sources")
    if not isinstance(sources, list) or not sources:
        raise HFCorpusBuildError("Config must contain a non-empty sources list.")
    if max_documents_per_source is not None and max_documents_per_source < 1:
        raise HFCorpusBuildError("max_documents_per_source must be positive.")

    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    candidates_dir, provenance_dir = output / "candidates", output / "provenance"
    candidates_dir.mkdir(exist_ok=True)
    provenance_dir.mkdir(exist_ok=True)
    rows: list[dict[str, Any]] = []
    source_reports: list[dict[str, Any]] = []
    rows_by_digest: dict[str, dict[str, Any]] = {}
    auth_token = token or os.environ.get("HF_TOKEN") or None

    for source in sources:
        if not isinstance(source, dict):
            raise HFCorpusBuildError("Every source entry must be an object.")
        repo_id = source.get("dataset_id")
        lane = source.get("lane")
        modality = source.get("modality", "text")
        fields = source.get("text_fields", ["text", "content", "code", "document"])
        if not isinstance(repo_id, str) or "/" not in repo_id:
            raise HFCorpusBuildError("Every source needs dataset_id in owner/name form.")
        if lane not in {"text_language", "code_software"}:
            raise HFCorpusBuildError(f"{repo_id}: lane must be text_language or code_software.")
        if modality != "text":
            raise HFCorpusBuildError(f"{repo_id}: this Foundation builder accepts text payloads only.")
        if not isinstance(fields, list) or not fields or any(not isinstance(x, str) for x in fields):
            raise HFCorpusBuildError(f"{repo_id}: text_fields must be a non-empty string list.")

        report = {
            "dataset_id": repo_id, "lane": lane, "status": "started",
            "documents_seen": 0, "documents_written": 0, "duplicates": 0,
            "duplicate_memberships_recorded": 0, "skipped_missing_text": 0, "error": None,
        }
        try:
            kwargs: dict[str, Any] = {
                "path": repo_id,
                "split": source.get("split", "train"),
                "streaming": True,
            }
            if auth_token:
                kwargs["token"] = auth_token
            if source.get("config"):
                kwargs["name"] = source["config"]
            if source.get("revision"):
                kwargs["revision"] = source["revision"]
            dataset = load_dataset(**kwargs)
            for index, item in enumerate(dataset):
                if max_documents_per_source is not None and report["documents_seen"] >= max_documents_per_source:
                    break
                report["documents_seen"] += 1
                content = _extract_text(item, fields)
                if not content:
                    report["skipped_missing_text"] += 1
                    continue
                raw = content.encode("utf-8")
                digest = hashlib.sha256(raw).hexdigest()
                membership = _membership(source, repo_id, lane, index)

                if digest in rows_by_digest:
                    existing = rows_by_digest[digest]
                    existing["source_memberships"].append(membership)
                    report["duplicates"] += 1
                    report["duplicate_memberships_recorded"] += 1
                    metadata_path = output / existing["provenance_path"]
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    metadata["source_memberships"] = existing["source_memberships"]
                    metadata_path.write_text(
                        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                    )
                    continue

                source_key = _safe_id(repo_id)
                sample_id = f"{source_key}-{index:09d}-{digest[:12]}"
                relative = f"candidates/{sample_id}.txt"
                provenance_relative = f"provenance/{sample_id}.json"
                (output / relative).write_bytes(raw)
                license_claim = source.get("license_claim")
                metadata = {
                    "source": repo_id,
                    "source_id": repo_id,
                    "dataset_id": repo_id,
                    "dataset_revision": source.get("revision"),
                    "split": source.get("split", "train"),
                    "record_index": index,
                    "lane": lane,
                    "modality": "text",
                    "license": license_claim,
                    "license_claim_origin": membership["license_claim_origin"],
                    "source_memberships": [membership],
                    "content_sha256": digest,
                    "training_authorized": False,
                    "rights_review_status": "not_reviewed",
                }
                (output / provenance_relative).write_text(
                    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                row = {
                    "sample_id": sample_id, "source_id": repo_id, "source": repo_id,
                    "lane": lane, "modality": "text", "split": "unassigned",
                    "path": relative, "provenance_path": provenance_relative,
                    "content_sha256": digest, "byte_count": len(raw),
                    "license": license_claim, "source_memberships": [membership],
                    "content_origin": "externally_authored",
                    "chatgpt_generated": False, "training_use": "candidate_only",
                    "training_authorized": False,
                }
                rows.append(row)
                rows_by_digest[digest] = row
                report["documents_written"] += 1
            report["status"] = "completed"
        except Exception as exc:
            report["status"] = "failed"
            report["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
        source_reports.append(report)

    lane_membership_counts = {
        lane: sum(
            any(membership["lane"] == lane for membership in row["source_memberships"])
            for row in rows
        )
        for lane in ("text_language", "code_software")
    }
    cross_lane_duplicates = sum(
        len({membership["lane"] for membership in row["source_memberships"]}) > 1
        for row in rows
    )
    manifest = {
        "schema_version": 1,
        "purpose": "aurora_unified_text_code_candidate_corpus",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "corpus_status": "unapproved_candidate_pack",
        "modalities": ["text"],
        "active_lanes": ["text_language", "code_software"],
        "target_tokens": int(config.get("target_tokens", 1_400_000_000)),
        "samples": rows,
        "unique_payloads_by_lane": lane_membership_counts,
        "cross_lane_duplicate_payloads": cross_lane_duplicates,
        "training_authorized": False,
        "training_started": False,
        "weights_changed": False,
        "note": "Code is stored as text payloads. Exact-content deduplication retains every source/lane membership; lane counts are unique payload memberships, not additive corpus tokens. Discovery and streaming do not grant rights. Review source terms and exact payloads; assign source-isolated splits and obtain exact-hash rights receipts before training.",
    }
    (output / "candidate-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output),
        "sources_configured": len(sources),
        "sources_completed": sum(x["status"] == "completed" for x in source_reports),
        "sources_failed": sum(x["status"] == "failed" for x in source_reports),
        "documents_written": len(rows),
        "unique_payload_bytes": sum(x["byte_count"] for x in rows),
        "unique_payloads_by_lane": lane_membership_counts,
        "cross_lane_duplicate_payloads": cross_lane_duplicates,
        "duplicate_memberships_recorded": sum(x["duplicate_memberships_recorded"] for x in source_reports),
        "training_authorized": False,
        "source_reports": source_reports,
    }
    (output / "build-report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/aurora-foundation-hf-sources.json")
    parser.add_argument("--output", default="data/foundation-hf-candidates")
    parser.add_argument("--max-documents-per-source", type=int, default=None,
                        help="Optional safety cap for a pilot run; omit for full streaming.")
    args = parser.parse_args()
    report = build_hf_candidate_corpus(
        args.config, args.output, max_documents_per_source=args.max_documents_per_source
    )
    print(json.dumps({k: v for k, v in report.items() if k != "source_reports"}, indent=2))
    return 0 if report["sources_failed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
