"""Prepare approved frontier text rows for AURORA's existing text trainer."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from typing import Any


class FrontierPreparationError(ValueError):
    pass


_TEXT_KEYS = ("text", "content", "question", "prompt", "instruction", "response", "answer", "completion", "solution", "transcript", "caption", "description")


def _extract_text(row: dict[str, Any]) -> str:
    parts = [f"{key}: {row[key].strip()}" for key in _TEXT_KEYS
             if isinstance(row.get(key), str) and row[key].strip()]
    messages = row.get("messages") or row.get("conversations")
    if isinstance(messages, list):
        for message in messages[:200]:
            if isinstance(message, dict):
                role = message.get("role") or message.get("from") or "speaker"
                body = message.get("content") or message.get("value")
                if isinstance(body, str) and body.strip():
                    parts.append(f"{str(role)[:80]}: {body.strip()}")
    return "\n".join(parts).strip()


def prepare_approved_frontier_text(staged_manifest: str | Path, staged_root: str | Path,
                                   output_root: str | Path, *,
                                   validation_fraction: float = 0.05,
                                   test_fraction: float = 0.05) -> dict[str, Any]:
    if not 0 < validation_fraction < 0.5 or not 0 < test_fraction < 0.5 or validation_fraction + test_fraction >= 1:
        raise FrontierPreparationError("Validation/test fractions must be positive and sum to less than one.")
    root, output = Path(staged_root).resolve(), Path(output_root).resolve()
    try:
        payload = json.loads(Path(staged_manifest).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FrontierPreparationError(f"Cannot read staged manifest: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1 or not isinstance(payload.get("records"), list):
        raise FrontierPreparationError("Invalid staged corpus manifest.")
    output.mkdir(parents=True, exist_ok=True)
    split_by_source: dict[str, str] = {}
    samples, rejected = [], {}
    for record in payload["records"]:
        if not isinstance(record, dict):
            rejected["invalid_record"] = rejected.get("invalid_record", 0) + 1
            continue
        context = record.get("source_context") or {}
        gates = {"rights_not_cleared": context.get("rights_status") == "cleared",
                 "privacy_not_approved": context.get("privacy_status") == "approved",
                 "quality_not_approved": context.get("quality_status") == "approved",
                 "training_not_approved": context.get("training_status") == "approved"}
        for reason, passed in gates.items():
            if not passed:
                rejected[reason] = rejected.get(reason, 0) + 1
        if not all(gates.values()):
            continue
        relative = record.get("artifact_ref")
        if not isinstance(relative, str) or Path(relative).name != relative:
            rejected["invalid_artifact_path"] = rejected.get("invalid_artifact_path", 0) + 1
            continue
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            rejected["missing_artifact"] = rejected.get("missing_artifact", 0) + 1
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            rejected["invalid_artifact"] = rejected.get("invalid_artifact", 0) + 1
            continue
        text = _extract_text(data) if isinstance(data, dict) else ""
        if not text:
            rejected["no_text_view"] = rejected.get("no_text_view", 0) + 1
            continue
        source_id = record.get("source_id")
        if not isinstance(source_id, str) or not source_id:
            rejected["missing_source_id"] = rejected.get("missing_source_id", 0) + 1
            continue
        if source_id not in split_by_source:
            bucket = int(hashlib.sha256(source_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
            split_by_source[source_id] = ("test" if bucket < test_fraction else
                "validation" if bucket < test_fraction + validation_fraction else "train")
        sample_id = str(record.get("sample_id") or hashlib.sha256(text.encode()).hexdigest())
        filename = re.sub(r"[^A-Za-z0-9_.-]+", "-", sample_id) + ".txt"
        raw = text.encode("utf-8")
        (output / filename).write_bytes(raw)
        samples.append({"sample_id": sample_id, "source_id": source_id,
            "content_sha256": hashlib.sha256(raw).hexdigest(), "path": filename,
            "split": split_by_source[source_id], "content_origin": "externally_authored",
            "chatgpt_generated": False, "training_use": "model_training",
            "capability_family": record.get("family"), "source_context": context})
    if not samples:
        raise FrontierPreparationError("No eligible text rows. Complete independent rights, privacy, quality and training approvals first.")
    manifest = {"schema_version": 1, "purpose": "aurora_text_model_training",
        "corpus_status": "rights_cleared_candidate_corpus", "samples": samples,
        "source_split_assignments": split_by_source,
        "provenance": {"conversion": "approved_frontier_text_v1"}}
    target = output / "manifest.json"
    target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"samples_prepared": len(samples),
        "split_counts": {s: sum(x["split"] == s for x in samples) for s in ("train", "validation", "test")},
        "rejected": rejected, "manifest": str(target), "multimodal_rows_flattened": 0}
