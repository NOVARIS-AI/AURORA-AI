"""Merge verified Hub payload samples into AURORA's six-field S1 shard format."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any


class MergeCandidatesError(ValueError):
    """Invalid candidate staging input or S1 output."""


def merge_hf_candidates_into_s1(
    candidate_manifest_path: str | Path,
    staging_root: str | Path,
    s1_root: str | Path,
) -> dict[str, Any]:
    manifest_path = Path(candidate_manifest_path)
    staging = Path(staging_root).resolve()
    root = Path(s1_root).resolve()
    s1_manifest_path = root / "aurora_s1_manifest.json"
    try:
        candidate = json.loads(manifest_path.read_text(encoding="utf-8"))
        s1 = json.loads(s1_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MergeCandidatesError(f"Cannot read candidate or S1 manifest: {exc}") from exc
    if candidate.get("purpose") != "aurora_multimodal_candidate_staging":
        raise MergeCandidatesError("Unexpected candidate manifest purpose.")
    schema = s1.get("record_schema")
    expected = ["id", "lane", "modality", "text", "media_paths", "metadata"]
    if schema != expected:
        raise MergeCandidatesError("S1 manifest does not use the six-field starter schema.")
    records = candidate.get("records")
    lanes = s1.get("lanes")
    if not isinstance(records, list) or not isinstance(lanes, list):
        raise MergeCandidatesError("Candidate records and S1 lanes must be lists.")
    lane_map = {item.get("lane"): item for item in lanes if isinstance(item, dict)}
    existing_ids: set[str] = set()
    for lane_info in lanes:
        shard_value = lane_info.get("shard_path") if isinstance(lane_info, dict) else None
        if not shard_value:
            continue
        shard_path = (root / shard_value).resolve()
        if root not in shard_path.parents or not shard_path.is_file():
            raise MergeCandidatesError(f"Existing shard path is invalid: {shard_value}")
        for line in shard_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                existing_row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise MergeCandidatesError(f"Invalid JSONL in existing shard {shard_value}: {exc}") from exc
            existing_id = existing_row.get("id")
            if isinstance(existing_id, str):
                existing_ids.add(existing_id)
    additions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    rejected: list[dict[str, str]] = []
    for row in records:
        if not isinstance(row, dict):
            rejected.append({"sample_id": "<unknown>", "reason": "record_not_object"})
            continue
        sample_id = row.get("sample_id")
        metadata_input = row.get("metadata")
        if not isinstance(metadata_input, dict):
            rejected.append({"sample_id": str(sample_id), "reason": "invalid_metadata"})
            continue
        lane = metadata_input.get("source_lane")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen or sample_id in existing_ids:
            rejected.append({"sample_id": str(sample_id), "reason": "missing_or_duplicate_id"})
            continue
        seen.add(sample_id)
        if not isinstance(lane, str) or not lane:
            rejected.append({"sample_id": sample_id, "reason": "missing_source_lane"})
            continue
        artifact_ref = row.get("artifact_ref")
        rel = Path(str(artifact_ref or ""))
        if rel.is_absolute() or not rel.parts or ".." in rel.parts:
            rejected.append({"sample_id": sample_id, "reason": "unsafe_artifact_path"})
            continue
        path = (staging / rel).resolve()
        if staging not in path.parents or not path.is_file():
            rejected.append({"sample_id": sample_id, "reason": "artifact_missing_or_outside_staging_root"})
            continue
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != row.get("content_sha256"):
            rejected.append({"sample_id": sample_id, "reason": "sha256_mismatch"})
            continue
        if lane not in lane_map:
            lane_map[lane] = {
                "lane": lane,
                "modality": row.get("modality", "unknown"),
                "source_repo": metadata_input.get("source_repo"),
                "config": None,
                "split": "train",
                "license_claim": metadata_input.get("license_claim"),
                "enabled": True,
                "sample_count": 0,
                "shard_path": None,
                "resolved_revision": metadata_input.get("source_revision"),
                "status": "staged_research_only",
                "training_candidate": False,
                "training_exclusion_reason": "rights_and_exact_sample_clearance_pending",
                "disable_reason": None,
                "source_collection": "huggingface_multi_source_payload_ingest",
            }
            lanes.append(lane_map[lane])
        media_type = str(row.get("media_type", "application/octet-stream"))
        modality = str(row.get("modality", lane_map[lane].get("modality", "unknown")))
        text = ""
        if media_type.startswith("text/") or media_type in {"application/json", "application/geo+json", "application/x-ndjson"}:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = ""
        suffix = path.suffix.lower()
        if not re.fullmatch(r"\.[a-z0-9]{1,10}", suffix):
            suffix = ".bin"
        media_dir = root / "media" / lane
        media_dir.mkdir(parents=True, exist_ok=True)
        media_file = media_dir / (hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:20] + suffix)
        if media_file.exists() and hashlib.sha256(media_file.read_bytes()).hexdigest() != digest:
            raise MergeCandidatesError(f"Media destination collision for sample {sample_id}.")
        if not media_file.exists():
            shutil.copyfile(path, media_file)
        media_paths = [{
            "reference": media_file.relative_to(root).as_posix(),
            "reference_root": "s1_corpus",
            "reference_type": "materialized_staged_payload",
            "modality": modality,
            "media_type": media_type,
            "sha256": digest,
            "bytes": len(raw),
        }]
        metadata = dict(metadata_input)
        metadata.update({
            "source_id": row.get("source_id"),
            "source_sample_id": sample_id,
            "source_media_type": media_type,
            "source_payload_sha256": digest,
            "source_payload_bytes": len(raw),
            "rights_status": "pending",
            "privacy_status": metadata.get("privacy_status", "not_independently_reviewed"),
            "quality_status": metadata.get("quality_status", "not_independently_reviewed"),
            "training_status": "not_approved",
            "training_candidate": False,
            "training_authorized": False,
            "merged_from": "data/hf-payload-candidates/manifest.json",
        })
        additions[lane].append({
            "id": sample_id,
            "lane": lane,
            "modality": modality,
            "text": text,
            "media_paths": media_paths,
            "metadata": metadata,
        })
    for lane, rows in additions.items():
        lane_info = lane_map[lane]
        existing_path = lane_info.get("shard_path")
        if existing_path:
            shard = (root / existing_path).resolve()
            if root not in shard.parents or not shard.is_file():
                raise MergeCandidatesError(f"Existing shard path is invalid for lane {lane}.")
            existing_rows = [json.loads(line) for line in shard.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            existing_rows = []
        shard_name = f"{lane}_shard_0000.jsonl"
        shard = root / "shards" / shard_name
        shard.parent.mkdir(parents=True, exist_ok=True)
        with shard.open("w", encoding="utf-8") as handle:
            for item in existing_rows + rows:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        lane_info.update({
            "sample_count": len(existing_rows) + len(rows),
            "shard_path": f"shards/{shard_name}",
            "status": "staged_research_only",
            "training_candidate": False,
            "training_exclusion_reason": "rights_and_exact_sample_clearance_pending",
            "source_collection": "merged_starter_and_huggingface_payloads",
        })
    s1["lanes"] = lanes
    s1["total_samples"] = sum(int(item.get("sample_count", 0) or 0) for item in lanes)
    s1["capability_lane_count"] = len(lanes)
    s1.setdefault("policy", {}).update({
        "hub_payload_candidates_merged": sum(len(items) for items in additions.values()),
        "hub_payload_training_authorized": False,
        "training_authorized": False,
        "training_started": False,
        "weights_updated": False,
    })
    s1_manifest_path.write_text(json.dumps(s1, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "merged_samples": sum(len(items) for items in additions.values()),
        "merged_lanes": sorted(additions),
        "rejected_samples": rejected,
        "total_samples": s1["total_samples"],
        "lane_count": len(lanes),
        "training_authorized": False,
        "training_started": False,
        "weights_updated": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", default="data/hf-payload-candidates/manifest.json")
    parser.add_argument("--staging-root", default="data/hf-payload-candidates/staging")
    parser.add_argument("--s1-root", default="aurora_s1_corpus")
    parser.add_argument("--report", default="reports/s1-hf-merge.json")
    args = parser.parse_args()
    try:
        report = merge_hf_candidates_into_s1(args.candidate_manifest, args.staging_root, args.s1_root)
    except (OSError, ValueError, MergeCandidatesError) as exc:
        parser.error(str(exc))
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
