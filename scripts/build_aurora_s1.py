"""Build AURORA S1 starter shards with bounded Hugging Face streaming.

The six-field sample envelope follows the user-provided starter format:
id, lane, modality, text, media_paths, metadata. Dataset/source provenance and
approval state are carried inside metadata. Media payloads are never written
by this builder; only safe references/metadata are retained for the separate
media-materialization approval pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aurora.frontier_corpus_stream import (
    FrontierStreamError, _close_stream, _collect_media_references, _load_stream,
    _safe_value,
)

LANE_REGISTRY: list[dict[str, Any]] = [
    {
        "lane": "text_language", "modality": "text",
        "repo_id": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT",
        "split": "train", "max_samples": 500, "enabled": True,
        "license_claim": "ODC-By-1.0 declared by source; verify exact release and upstream content terms",
        "revision": None,
    },
    {
        "lane": "code_software", "modality": "code",
        "repo_id": "bigcode/the-stack-smol", "config": "data/python",
        "split": "train", "max_samples": 300, "enabled": False,
        "disable_reason": "Access terms and per-file original licence handling require review before streaming.",
        "license_claim": "unverified",
    },
    {
        "lane": "mathematics", "modality": "text_reasoning",
        "repo_id": "AI-MO/NuminaMath-CoT", "config": None,
        "split": "train", "max_samples": 300, "enabled": True,
        "license_claim": "verify exact dataset card and solution provenance; no training approval implied",
        "revision": "9d8d210c9f6a36c8f3cd84045668c9b7800ef517",
    },
    {
        "lane": "images_diagrams", "modality": "image_text",
        "repo_id": "HuggingFaceM4/the_cauldron", "config": "ai2d",
        "split": "train", "max_samples": 200, "enabled": False,
        "disable_reason": "The Cauldron is a mixture; AI2D subset and paired prompt rights need independent review.",
        "license_claim": "unverified_per_subset",
    },
    {
        "lane": "structured_data", "modality": "table_text",
        "repo_id": "wikitablequestions", "config": None,
        "split": "train", "max_samples": 200, "enabled": False,
        "disable_reason": "Exact Hub dataset identity/config and source licence are not yet verified.",
        "license_claim": "unverified",
    },
]


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _first_text(row: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = _text(row.get(key))
        if value:
            return value
    return ""


def normalize_record(entry: dict[str, Any], row: dict[str, Any], idx: int,
                     source_meta: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize one source row into the stable six-field S1 envelope."""
    lane = entry["lane"]
    text = ""
    media_paths: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {}

    if lane == "text_language":
        text = _first_text(row, "text", "content", "document")
        metadata.update({k: _safe_value(row.get(k)) for k in ("url", "score", "dump", "date") if k in row})
    elif lane == "code_software":
        content = _first_text(row, "content", "code", "text")
        if content:
            lang = _first_text(row, "lang", "language") or "python"
            text = f"```{lang.lower()}\n{content}\n```"
        metadata.update({k: _safe_value(row.get(k)) for k in ("max_stars_repo_name", "repository", "path", "license") if k in row})
    elif lane == "mathematics":
        problem = _first_text(row, "problem", "question")
        solution = _first_text(row, "solution", "answer")
        if problem and solution:
            # Store the provided solution as ordinary solution text. Do not require
            # hidden chain-of-thought dumps or wrap them in a <think> protocol.
            text = f"Problem:\n{problem}\n\nSolution:\n{solution}"
        metadata.update({k: _safe_value(row.get(k)) for k in ("source", "subject", "level", "type") if k in row})
    elif lane == "images_diagrams":
        prompts = row.get("texts")
        if isinstance(prompts, list) and prompts:
            first = prompts[0] if isinstance(prompts[0], dict) else {}
            question = _first_text(first, "user", "question", "prompt")
            answer = _first_text(first, "assistant", "answer", "response")
            text = "\n".join(x for x in (question, answer) if x)
        elif isinstance(row.get("question"), str):
            text = _first_text(row, "question", "answer")
        media_paths = _collect_media_references(row, ["image"])
        metadata["media_payload_policy"] = "reference_only_no_binary_write"
    elif lane == "structured_data":
        question = _first_text(row, "question")
        table = row.get("table")
        answers = row.get("answers", row.get("answer", []))
        if question and table is not None:
            table_safe = _safe_value(table)
            answer_text = ", ".join(str(x) for x in answers) if isinstance(answers, list) else str(answers or "")
            text = "Table JSON:\n" + json.dumps(table_safe, ensure_ascii=False, sort_keys=True) + "\n\nQuestion: " + question
            if answer_text:
                text += "\nAnswer: " + answer_text
    if not text.strip() and not media_paths:
        return None

    canonical = json.dumps(
        {"lane": lane, "text": text, "media_paths": media_paths},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    sample_id = f"aurora_{lane}_{idx:06d}_{digest[:12]}"
    metadata.update(source_meta)
    metadata.update({
        "source_row_index": idx,
        "sample_sha256": digest,
        "rights_status": "pending",
        "privacy_status": "not_independently_reviewed",
        "quality_status": "not_independently_reviewed",
        "training_status": "not_approved",
    })
    return {
        "id": sample_id,
        "lane": lane,
        "modality": entry["modality"],
        "text": text,
        "media_paths": media_paths,
        "metadata": metadata,
    }


def build_corpus(output_dir: str | Path, *, max_samples_per_source: int | None = None,
                 max_total_samples: int = 1_500) -> dict[str, Any]:
    root = Path(output_dir)
    shard_dir = root / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    lanes: list[dict[str, Any]] = []
    total = 0

    for entry in LANE_REGISTRY:
        lane = entry["lane"]
        limit = min(entry["max_samples"], max_samples_per_source) if max_samples_per_source else entry["max_samples"]
        lane_info = {
            "lane": lane, "modality": entry["modality"], "source_repo": entry["repo_id"],
            "config": entry.get("config"), "split": entry["split"],
            "license_claim": entry.get("license_claim", "unverified"),
            "enabled": entry.get("enabled", True), "sample_count": 0,
            "shard_path": None, "resolved_revision": None, "status": "disabled",
            "disable_reason": entry.get("disable_reason"),
        }
        if not entry.get("enabled", True):
            lanes.append(lane_info)
            continue
        if total >= max_total_samples:
            lane_info["status"] = "not_attempted_global_limit"
            lanes.append(lane_info)
            continue

        source = {"path": entry["repo_id"], "config": entry.get("config"),
                  "split": entry["split"], "revision": entry.get("revision")}
        try:
            stream = iter(_load_stream(source))
            revision = source.get("_resolved_revision")
            lane_info["resolved_revision"] = revision
            lane_info["status"] = "streaming"
            shard_path = shard_dir / f"{lane}_shard_0000.jsonl"
            saved = 0
            with shard_path.open("w", encoding="utf-8") as handle:
                for idx, row in enumerate(stream):
                    if saved >= limit or total >= max_total_samples:
                        break
                    raw = dict(row)
                    source_meta = {
                        "source_repo": entry["repo_id"],
                        "source_config": entry.get("config"),
                        "source_split": entry["split"],
                        "source_revision": revision,
                        "source_url": f"https://huggingface.co/datasets/{entry['repo_id']}",
                        "license_claim_unverified": entry.get("license_claim", "unverified"),
                        "source_collection": "user_supplied_s1_starter_script",
                    }
                    normalized = normalize_record(entry, raw, idx, source_meta)
                    if normalized is None:
                        continue
                    handle.write(json.dumps(normalized, ensure_ascii=False) + "\n")
                    saved += 1
                    total += 1
            _close_stream(stream)
            lane_info.update({"sample_count": saved, "shard_path": str(shard_path),
                              "status": "staged" if saved else "empty"})
        except Exception as exc:
            lane_info["status"] = "source_error"
            lane_info["error"] = str(exc)[:1000]
        lanes.append(lane_info)

    manifest = {
        "schema_version": 1, "project": "AURORA", "stage": "S1_data_readiness",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_samples": total, "lanes": lanes,
        "record_schema": ["id", "lane", "modality", "text", "media_paths", "metadata"],
        "policy": {
            "streaming": True, "bulk_download": False,
            "media_payloads_materialized": False,
            "public_access_is_not_training_permission": True,
            "all_source_approvals_pending": True,
            "training_authorized": False, "training_started": False,
            "weights_updated": False,
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "aurora_s1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="aurora_s1_corpus")
    parser.add_argument("--max-samples-per-source", type=int, default=None)
    parser.add_argument("--max-total-samples", type=int, default=1_500)
    args = parser.parse_args()
    if args.max_samples_per_source is not None and args.max_samples_per_source < 1:
        parser.error("--max-samples-per-source must be positive")
    if args.max_total_samples < 1:
        parser.error("--max-total-samples must be positive")
    manifest = build_corpus(args.output_dir,
                            max_samples_per_source=args.max_samples_per_source,
                            max_total_samples=args.max_total_samples)
    print(f"[AURORA S1] Built {manifest['total_samples']} staged samples.")
    print(f"[MANIFEST] {Path(args.output_dir) / 'aurora_s1_manifest.json'}")
    for lane in manifest["lanes"]:
        print(f"{lane['lane']}: {lane['status']} ({lane['sample_count']})")


if __name__ == "__main__":
    main()
