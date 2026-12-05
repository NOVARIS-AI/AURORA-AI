"""Explainable heuristic quality and domain signals for curated text.

Signals are triage hints, not factual verification, safety screening, language
certification, or training approval. The analyser never deletes documents.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
_URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)

_DOMAIN_TERMS = {
    "mathematics": {"equation", "algebra", "geometry", "theorem", "fraction", "number", "calculate", "formula", "variable", "derivative", "integral"},
    "computer_science": {"algorithm", "computer", "software", "python", "function", "variable", "database", "network", "program", "code", "compiler"},
    "biology": {"cell", "organism", "biology", "tissue", "species", "gene", "enzyme", "photosynthesis", "ecosystem", "organ"},
    "chemistry": {"atom", "molecule", "chemical", "reaction", "element", "compound", "acid", "base", "bond", "solution"},
    "physics": {"force", "energy", "motion", "velocity", "mass", "gravity", "electric", "magnetic", "wave", "particle"},
    "education": {"student", "teacher", "learning", "lesson", "school", "classroom", "curriculum", "assessment", "education", "study"},
    "history": {"history", "century", "historical", "empire", "civilisation", "civilization", "dynasty", "revolution", "ancient", "colony"},
}
_ENGLISH_HINTS = {"the", "and", "that", "with", "from", "this", "which", "are", "was", "have", "for", "you", "their", "they", "not", "but"}


def analyse_document(text: str) -> dict[str, Any]:
    """Return conservative, reproducible indicators for one document."""
    words = [word.lower() for word in _WORD_RE.findall(text)]
    counts = Counter(words)
    word_count = len(words)
    unique_ratio = len(set(words)) / word_count if word_count else 0.0
    alpha_chars = sum(char.isalpha() for char in text)
    printable_chars = sum(char.isprintable() or char in "\n\t\r" for char in text)
    nonspace_chars = sum(not char.isspace() for char in text)
    alpha_ratio = alpha_chars / nonspace_chars if nonspace_chars else 0.0
    url_count = len(_URL_RE.findall(text))
    sentence_count = len([part for part in re.split(r"[.!?]+", text) if part.strip()])
    repeated_word_ratio = (
        sum(count - 1 for count in counts.values()) / word_count if word_count else 0.0
    )

    domain_scores = {
        domain: sum(counts[term] for term in terms)
        for domain, terms in _DOMAIN_TERMS.items()
    }
    max_score = max(domain_scores.values(), default=0)
    domains = [
        {"label": domain, "matched_terms": score}
        for domain, score in sorted(
            domain_scores.items(), key=lambda item: (-item[1], item[0])
        )
        if score > 0 and score >= max(2, max_score * 0.5)
    ][:3]

    english_hits = sum(counts[term] for term in _ENGLISH_HINTS)
    english_ratio = english_hits / word_count if word_count else 0.0
    if word_count >= 20 and english_hits >= 3 and english_ratio >= 0.025:
        language = "en"
        language_status = "heuristic_candidate"
    else:
        language = "unknown"
        language_status = "insufficient_evidence_or_unsupported_language"

    flags: list[str] = []
    if word_count < 20:
        flags.append("very_short_document")
    if unique_ratio < 0.35 and word_count >= 20:
        flags.append("low_lexical_diversity")
    if repeated_word_ratio > 0.35 and word_count >= 20:
        flags.append("high_repeated_word_ratio")
    if alpha_ratio < 0.45 and nonspace_chars >= 30:
        flags.append("low_alphabetic_character_ratio")
    if url_count >= 3:
        flags.append("url_heavy_document")
    if printable_chars < len(text):
        flags.append("contains_nonprintable_characters")

    return {
        "word_count": word_count,
        "character_count": len(text),
        "sentence_count_heuristic": sentence_count,
        "unique_word_ratio": round(unique_ratio, 4),
        "alphabetic_character_ratio": round(alpha_ratio, 4),
        "repeated_word_ratio": round(repeated_word_ratio, 4),
        "url_count": url_count,
        "language": language,
        "language_status": language_status,
        "domain_candidates": domains,
        "quality_flags": flags,
        "quality_status": "needs_review" if flags else "no_basic_flags",
        "limitations": [
            "Language and domain labels are heuristic candidates, not reliable classification.",
            "Basic text statistics do not establish correctness, usefulness, originality, or safety.",
            "No document is removed or approved based on these indicators.",
        ],
    }


def analyse_curated_manifest(
    manifest_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Analyse each curated JSONL document and preserve its source identity."""
    source = Path(manifest_path)
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {exc}") from exc
            if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                raise ValueError(f"Manifest line {line_number} must contain document text.")
            analysis = analyse_document(record["text"])
            rows.append({
                "document_id": record.get("document_id"),
                "source_id": record.get("source_id"),
                "split": record.get("split"),
                "content_sha256": record.get("content_sha256"),
                "analysis": analysis,
                "rights_review_status": record.get(
                    "rights_review_status", "requires_human_review"
                ),
                "training_eligibility": "not_assessed",
            })

    report = {
        "schema_version": 1,
        "pipeline": "aurora_dataset_quality_v1",
        "input_manifest": str(source),
        "document_count": len(rows),
        "language_candidate_counts": dict(Counter(
            row["analysis"]["language"] for row in rows
        )),
        "quality_flag_counts": dict(Counter(
            flag for row in rows for flag in row["analysis"]["quality_flags"]
        )),
        "documents_needing_review": sum(
            bool(row["analysis"]["quality_flags"]) for row in rows
        ),
        "training_eligibility_granted": False,
        "documents": rows,
        "limitations": [
            "This report is a heuristic triage aid, not a quality, factual, safety, or legal certification.",
            "No data is deleted, moved between splits, or approved for training.",
        ],
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
