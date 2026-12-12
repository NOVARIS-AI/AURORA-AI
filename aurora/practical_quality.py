"""Conversation-specific quality triage for the Practical Track.

Reports structural and heuristic issues without copying message text, changing
splits, deciding factual correctness, or granting training permission.
"""
from __future__ import annotations

import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SPLITS = ("train.jsonl", "validation.jsonl", "test.jsonl")
_PLACEHOLDERS = {
    "todo", "tbd", "lorem ipsum", "your answer here", "insert answer",
    "placeholder", "coming soon", "n/a",
}
_WORD_RE = re.compile(r"\b[\w']+\b", re.UNICODE)


def _normalise(text: str) -> str:
    return " ".join(text.casefold().split())


def _digest(text: str) -> str:
    return hashlib.sha256(_normalise(text).encode("utf-8")).hexdigest()


def _stats(values: list[int]) -> dict[str, int | float]:
    if not values:
        return {"min": 0, "median": 0, "mean": 0, "max": 0}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": round(statistics.fmean(values), 2),
        "max": max(values),
    }


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path.name}:{line_no}: row must be a JSON object")
        rows.append(value)
    return rows


def _messages_issue(messages: Any) -> list[str]:
    if not isinstance(messages, list) or len(messages) < 2:
        return ["invalid_message_structure"]
    if any(not isinstance(item, dict) for item in messages):
        return ["invalid_message_structure"]
    issues = []
    roles = [item.get("role") for item in messages]
    if any(not isinstance(role, str) for role in roles):
        return ["invalid_message_structure"]
    if roles.count("user") == 0:
        issues.append("missing_user_turn")
    if roles.count("assistant") == 0:
        issues.append("missing_assistant_turn")
    if roles[0] not in {"system", "user"}:
        issues.append("unusual_first_role")
    for item in messages:
        content = item.get("content")
        if not isinstance(content, str) or not content.strip():
            issues.append("empty_or_nontext_message")
            break
    return issues




def _word_shingles(text: str, size: int = 3) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(_normalise(text))
    if not words:
        return set()
    if len(words) < size:
        return {tuple(words)}
    return {tuple(words[index:index + size]) for index in range(len(words) - size + 1)}


def _near_duplicate_prompts(rows_by_split: dict[str, list[dict[str, Any]]],
                            threshold: float = 0.85,
                            max_candidates: int = 25000) -> dict[str, Any]:
    """Find likely near-duplicate prompts without storing prompt text in the report."""
    records = []
    inverted: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for filename in SPLITS:
        for index, row in enumerate(rows_by_split[filename], 1):
            messages = row.get("messages") if isinstance(row.get("messages"), list) else []
            prompts = [
                item.get("content", "").strip()
                for item in messages
                if isinstance(item, dict) and item.get("role") == "user"
                and isinstance(item.get("content"), str) and item.get("content", "").strip()
            ]
            if not prompts:
                continue
            prompt = prompts[-1]
            shingles = _word_shingles(prompt)
            record_index = len(records)
            records.append({
                "location": f"{filename}:{index}",
                "digest": _digest(prompt),
                "shingles": shingles,
            })
            for shingle in shingles:
                inverted[shingle].append(record_index)

    candidate_pairs: set[tuple[int, int]] = set()
    truncated = False
    for indices in inverted.values():
        if len(indices) < 2:
            continue
        for left_pos in range(len(indices)):
            for right_pos in range(left_pos + 1, len(indices)):
                left, right = indices[left_pos], indices[right_pos]
                if records[left]["digest"] == records[right]["digest"]:
                    continue
                pair = (left, right) if left < right else (right, left)
                candidate_pairs.add(pair)
                if len(candidate_pairs) >= max_candidates:
                    truncated = True
                    break
            if truncated:
                break
        if truncated:
            break

    matches = []
    for left, right in sorted(candidate_pairs):
        left_shingles = records[left]["shingles"]
        right_shingles = records[right]["shingles"]
        union = left_shingles | right_shingles
        similarity = len(left_shingles & right_shingles) / len(union) if union else 0.0
        if similarity >= threshold:
            matches.append({
                "left": records[left]["location"],
                "right": records[right]["location"],
                "left_prompt_sha256": records[left]["digest"],
                "right_prompt_sha256": records[right]["digest"],
                "jaccard_similarity": round(similarity, 4),
                "cross_split": records[left]["location"].split(":", 1)[0] != records[right]["location"].split(":", 1)[0],
            })
    return {
        "threshold": threshold,
        "shingle_size": 3,
        "candidate_pairs_examined": len(candidate_pairs),
        "candidate_limit": max_candidates,
        "candidate_search_truncated": truncated,
        "matches": matches,
        "match_count": len(matches),
        "cross_split_match_count": sum(match["cross_split"] for match in matches),
    }


def audit_practical_quality(data_dir: str | Path) -> dict[str, Any]:
    """Create a privacy-minimising, deterministic quality report for split JSONL files."""
    root = Path(data_dir)
    split_reports: dict[str, Any] = {}
    corpus_sha256: dict[str, str] = {}
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    all_prompt_locations: dict[str, list[str]] = defaultdict(list)
    total_rows = 0
    issue_counts: Counter[str] = Counter()
    prompt_lengths: list[int] = []
    answer_lengths: list[int] = []
    source_counts: Counter[str] = Counter()
    skill_counts: Counter[str] = Counter()
    for filename in SPLITS:
        path = root / filename
        if not path.is_file():
            raise ValueError(f"Missing required split: {filename}")
        rows = _read_rows(path)
        rows_by_split[filename] = rows
        corpus_sha256[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
        total_rows += len(rows)
        prompt_hashes: dict[str, list[int]] = defaultdict(list)
        answer_hashes: dict[str, list[int]] = defaultdict(list)
        issues_by_row = []
        split_prompt_lengths = []
        split_answer_lengths = []
        for index, row in enumerate(rows, 1):
            issues = _messages_issue(row.get("messages"))
            messages = row.get("messages") if isinstance(row.get("messages"), list) else []
            users = [m.get("content", "") for m in messages if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str)]
            assistants = [m.get("content", "") for m in messages if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), str)]
            prompt = users[-1].strip() if users else ""
            answer = assistants[-1].strip() if assistants else ""
            p_words, a_words = len(_WORD_RE.findall(prompt)), len(_WORD_RE.findall(answer))
            if prompt:
                split_prompt_lengths.append(p_words)
                prompt_lengths.append(p_words)
                digest = _digest(prompt)
                prompt_hashes[digest].append(index)
                all_prompt_locations[digest].append(f"{filename}:{index}")
            if answer:
                split_answer_lengths.append(a_words)
                answer_lengths.append(a_words)
                answer_hashes[_digest(answer)].append(index)
            if not prompt:
                issues.append("missing_user_prompt")
            elif p_words < 3:
                issues.append("very_short_user_prompt")
            if not answer:
                issues.append("missing_assistant_answer")
            elif a_words < 5:
                issues.append("very_short_assistant_answer")
            if answer and any(marker in _normalise(answer) for marker in _PLACEHOLDERS):
                issues.append("placeholder_like_answer")
            if len(issues) > 0:
                issue_counts.update(set(issues))
                issues_by_row.append({
                    "row": index,
                    "source_id": (row.get("metadata") or {}).get("source_id") if isinstance(row.get("metadata"), dict) else None,
                    "flags": sorted(set(issues)),
                })
            metadata = row.get("metadata")
            if isinstance(metadata, dict) and isinstance(metadata.get("source_id"), str):
                source_counts[metadata["source_id"]] += 1
        prompt_duplicate_groups = [indices for indices in prompt_hashes.values() if len(indices) > 1]
        answer_duplicate_groups = [indices for indices in answer_hashes.values() if len(indices) > 1]
        split_reports[filename] = {
            "rows": len(rows),
            "prompt_word_counts": _stats(split_prompt_lengths),
            "answer_word_counts": _stats(split_answer_lengths),
            "exact_duplicate_prompt_groups": len(prompt_duplicate_groups),
            "exact_duplicate_answer_groups": len(answer_duplicate_groups),
            "duplicate_prompt_rows": sum(len(group) for group in prompt_duplicate_groups),
            "duplicate_answer_rows": sum(len(group) for group in answer_duplicate_groups),
            "rows_flagged": len(issues_by_row),
            "row_flags": issues_by_row,
        }
    cross_split_prompt_leakage = [
        {"prompt_sha256": digest, "locations": locations}
        for digest, locations in sorted(all_prompt_locations.items())
        if len({location.split(":", 1)[0] for location in locations}) > 1
    ]
    near_duplicates = _near_duplicate_prompts(rows_by_split)
    warnings = []
    if near_duplicates["match_count"]:
        warnings.append("Near-duplicate prompts detected; manually inspect the reported row pairs.")
    if near_duplicates["cross_split_match_count"]:
        warnings.append("Near-duplicate prompts occur across splits; investigate possible evaluation leakage.")
    if near_duplicates["candidate_search_truncated"]:
        warnings.append("Near-duplicate candidate search reached its safety cap; results may be incomplete.")
    if total_rows == 0:
        warnings.append("All Practical splits are empty.")
    if cross_split_prompt_leakage:
        warnings.append("Exact user-prompt duplicates occur across splits; investigate possible evaluation leakage.")
    return {
        "schema_version": 1,
        "pipeline": "aurora_practical_conversation_quality_v1",
        "status": "review_required" if issue_counts or cross_split_prompt_leakage or near_duplicates["match_count"] or near_duplicates["candidate_search_truncated"] else "no_basic_flags",
        "total_examples": total_rows,
        "corpus_sha256": dict(sorted(corpus_sha256.items())),
        "split_reports": split_reports,
        "prompt_word_counts": _stats(prompt_lengths),
        "answer_word_counts": _stats(answer_lengths),
        "source_example_counts": dict(sorted(source_counts.items())),
        "skill_example_counts": dict(sorted(skill_counts.items())),
        "issue_counts": dict(sorted(issue_counts.items())),
        "cross_split_exact_prompt_duplicates": cross_split_prompt_leakage,
        "near_duplicate_prompt_analysis": near_duplicates,
        "training_eligibility_granted": False,
        "training_authorized": False,
        "data_modified": False,
        "limitations": [
            "Length, repetition and placeholder checks are heuristic triage signals, not measures of factuality, usefulness, safety or correctness.",
            "Near-duplicate prompt triage uses three-word-shingle Jaccard similarity; it is heuristic and may miss paraphrases or flag similar templates.",
            "Near-duplicate candidate analysis is capped; a truncated result is explicitly marked incomplete.",
            "The report omits message text and does not replace source rights, privacy or human quality review.",
            "This report never grants training permission or changes the corpus.",
        ],
        "warnings": warnings,
    }
