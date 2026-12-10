#!/usr/bin/env python3
"""Audit a real Practical Track corpus and fail closed on missing rights evidence.

This tool does not decide legal questions. It verifies that a human-reviewed,
versioned source register contains the required evidence and that the supplied
JSONL package passes structural, provenance, split, duplicate and eval-isolation
checks. A passing report is only as trustworthy as the source review behind it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

SPLITS = ("train.jsonl", "validation.jsonl", "test.jsonl")
REQUIRED_SOURCE_FIELDS = (
    "source_id", "source_revision", "license_id", "permission_basis",
    "rights_evidence", "reviewed_by", "reviewed_at", "privacy_reviewed",
    "training_authorized",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path.name}:{line_no}: each JSONL row must be an object")
        rows.append(row)
    return rows


def audit(data_dir: Path, policy_path: Path) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if policy.get("schema_version") != 1:
        errors.append("Unsupported or missing source-policy schema_version (expected 1).")
    sources = policy.get("sources", {})
    if not isinstance(sources, dict) or not sources:
        errors.append("No human-reviewed training-authorized sources are registered.")

    source_rows: Counter[str] = Counter()
    split_rows: dict[str, list[dict[str, Any]]] = {}
    hashes: dict[str, str] = {}
    prompt_sets: dict[str, set[str]] = {}
    for filename in SPLITS:
        path = data_dir / filename
        if not path.is_file():
            errors.append(f"Missing required split: {filename}")
            continue
        hashes[filename] = digest(path)
        try:
            rows = read_jsonl(path)
        except (UnicodeDecodeError, ValueError) as exc:
            errors.append(str(exc))
            continue
        if not rows:
            errors.append(f"{filename} is empty.")
        split_rows[filename] = rows
        prompts: set[str] = set()
        for index, row in enumerate(rows, 1):
            messages = row.get("messages")
            metadata = row.get("metadata")
            if not isinstance(messages, list) or len(messages) < 2:
                errors.append(f"{filename}:{index} needs a messages list with at least system/user turns.")
                continue
            if not all(isinstance(m, dict) and isinstance(m.get("role"), str)
                       and isinstance(m.get("content"), str) and m["content"].strip()
                       for m in messages):
                errors.append(f"{filename}:{index} contains an invalid or empty message.")
            if not isinstance(metadata, dict):
                errors.append(f"{filename}:{index} is missing metadata.")
                continue
            source_id = metadata.get("source_id")
            if not isinstance(source_id, str) or not source_id:
                errors.append(f"{filename}:{index} is missing metadata.source_id.")
                continue
            source_rows[source_id] += 1
            registered = sources.get(source_id)
            if not isinstance(registered, dict):
                errors.append(f"{filename}:{index} references unregistered source {source_id!r}.")
                continue
            missing = [field for field in REQUIRED_SOURCE_FIELDS if registered.get(field) in (None, "", False)]
            if missing:
                errors.append(f"Source {source_id!r} lacks required review fields: {', '.join(missing)}.")
            if registered.get("training_authorized") is not True:
                errors.append(f"Source {source_id!r} is not explicitly training-authorized.")
            if registered.get("privacy_reviewed") is not True:
                errors.append(f"Source {source_id!r} has not passed privacy review.")
            reviewed_at = registered.get("reviewed_at")
            try:
                date.fromisoformat(reviewed_at)
            except (TypeError, ValueError):
                errors.append(f"Source {source_id!r} has an invalid reviewed_at date.")
            if metadata.get("source_revision") != registered.get("source_revision"):
                errors.append(f"{filename}:{index} source revision does not match registry for {source_id!r}.")
            user_prompts = [m["content"].strip().casefold() for m in messages if m.get("role") == "user"]
            prompts.update(user_prompts)
        prompt_sets[filename] = prompts

    for left, right in (("train.jsonl", "validation.jsonl"), ("train.jsonl", "test.jsonl"),
                        ("validation.jsonl", "test.jsonl")):
        if prompt_sets.get(left, set()) & prompt_sets.get(right, set()):
            errors.append(f"User-prompt leakage detected between {left} and {right}.")

    eval_path = data_dir / "eval_tasks.jsonl"
    eval_count = 0
    if eval_path.is_file():
        hashes["eval_tasks.jsonl"] = digest(eval_path)
        try:
            tasks = read_jsonl(eval_path)
            eval_count = len(tasks)
            ids = [t.get("task_id") for t in tasks]
            if any(not isinstance(value, str) or not value for value in ids) or len(ids) != len(set(ids)):
                errors.append("Evaluation task IDs must be unique, non-empty strings.")
            eval_prompts = {str(t.get("prompt", "")).strip().casefold() for t in tasks}
            for split, prompts in prompt_sets.items():
                if eval_prompts & prompts:
                    errors.append(f"Evaluation prompt leakage detected in {split}.")
        except (UnicodeDecodeError, ValueError) as exc:
            errors.append(str(exc))
    else:
        warnings.append("No eval_tasks.jsonl found; fixed held-out evaluation coverage remains incomplete.")

    total = sum(len(rows) for rows in split_rows.values())
    if len(source_rows) < int(policy.get("minimum_distinct_sources", 1)):
        errors.append("Corpus does not meet minimum_distinct_sources.")
    if total < int(policy.get("minimum_training_examples", 1)):
        errors.append("Corpus does not meet minimum_training_examples.")
    if total and len(source_rows) == 1:
        warnings.append("Only one source contributes data; assess domain and style concentration.")

    return {
        "schema_version": 1,
        "audit_status": "passed" if not errors else "blocked",
        "training_authorized": bool(not errors and total > 0),
        "not_a_capability_claim": True,
        "instruction_examples": total,
        "split_counts": {name: len(rows) for name, rows in split_rows.items()},
        "evaluation_tasks": eval_count,
        "source_counts": dict(sorted(source_rows.items())),
        "sha256": hashes,
        "source_policy_sha256": digest(policy_path),
        "errors": sorted(set(errors)),
        "warnings": sorted(set(warnings)),
        "review_boundary": "Automated checks verify declared evidence; they do not grant rights or replace legal, privacy, safety, or quality review.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--source-policy", type=Path, default=Path("configs/practical-corpus-source-policy.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.data_dir, args.source_policy)
    output = args.output or args.data_dir / "practical_corpus_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path = args.data_dir / "dataset_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["training_authorized"] = report["training_authorized"]
        manifest["practical_corpus_audit"] = {
            "audit_status": report["audit_status"],
            "report_sha256": digest(output),
            "source_policy_sha256": report["source_policy_sha256"],
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("audit_status", "training_authorized", "instruction_examples", "source_counts", "errors", "warnings")}, indent=2))
    if report["audit_status"] != "passed":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
