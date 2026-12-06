"""Automatic exposure lane for broad Knowledge Ocean observations.

Exposure is deliberately separate from endorsement and weight training. Public,
robots-permitted observations can be catalogued without page-by-page human
approval. Every observation remains source-attributed and explicitly unverified.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


class KnowledgeExposureError(ValueError):
    """Raised when an exposure ledger cannot be built safely."""


_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_SECRET = re.compile(r"\b(?:api[_-]?key|access[_-]?token|secret|password)\s*[:=]\s*[^\s,;]{8,}", re.I)
_WORDS = re.compile(r"[a-z][a-z0-9'-]{2,}", re.I)
_SENTENCES = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_TOPIC_STOP = {
    "about", "after", "also", "among", "because", "been", "being", "between",
    "could", "does", "from", "have", "into", "more", "most", "other", "over",
    "said", "such", "than", "that", "their", "there", "these", "they", "this",
    "those", "through", "under", "very", "were", "what", "when", "where",
    "which", "while", "with", "would", "your", "will", "http", "https",
}
_CONTENT_MARKERS = {
    "research_or_science": ("abstract", "methodology", "experiment", "dataset", "journal", "doi"),
    "education": ("lesson", "course", "tutorial", "textbook", "lecture", "student"),
    "news_or_reporting": ("reporter", "breaking", "correspondent", "press release", "published"),
    "opinion_or_discussion": ("i think", "in my opinion", "discussion", "comment", "forum", "reddit"),
    "software_or_documentation": ("api", "documentation", "function", "repository", "install", "github"),
    "government_or_policy": ("government", "ministry", "regulation", "policy", "law", "official"),
}


def _safe_artifact(root: Path, relative: str) -> Path:
    path = Path(relative)
    if not relative or path.is_absolute() or any(part in {"", ".."} for part in path.parts):
        raise KnowledgeExposureError("A source artifact must use a safe relative path.")
    cursor = root
    for part in path.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise KnowledgeExposureError("Symlinked source artifacts are not accepted.")
    resolved = cursor.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve(strict=True)) or not resolved.is_file():
        raise KnowledgeExposureError("Source artifact must be a regular file inside the crawl directory.")
    return resolved


def _profile_for(host: str, profiles: dict[str, Any]) -> dict[str, Any]:
    normalized = host.lower().rstrip(".")
    matches = [
        (domain.lower().rstrip("."), profile)
        for domain, profile in profiles.items()
        if normalized == domain.lower().rstrip(".")
        or normalized.endswith("." + domain.lower().rstrip("."))
    ]
    if not matches:
        return {"source_type": "unclassified", "evidence_role": "unknown"}
    return max(matches, key=lambda item: len(item[0]))[1]


def _classify_content(text: str, source_type: str) -> list[str]:
    lowered = text.lower()
    labels = [label for label, markers in _CONTENT_MARKERS.items() if any(marker in lowered for marker in markers)]
    if source_type and source_type != "unclassified":
        labels.append(source_type)
    return sorted(set(labels or ["general_information"]))


def _topic_terms(text: str, limit: int = 8) -> list[str]:
    counts = Counter(
        word.lower() for word in _WORDS.findall(text)
        if word.lower() not in _TOPIC_STOP and len(word) > 3
    )
    return [word for word, _ in counts.most_common(limit)]


def _privacy_flags(text: str) -> list[str]:
    flags = []
    if _EMAIL.search(text):
        flags.append("email_address_pattern")
    if _PHONE.search(text):
        flags.append("phone_number_pattern")
    if _SECRET.search(text):
        flags.append("possible_secret_or_credential")
    return flags


def _quality_signals(text: str) -> dict[str, Any]:
    words = _WORDS.findall(text)
    replacement_count = text.count("\ufffd")
    control_count = sum(1 for char in text if ord(char) < 32 and char not in "\n\r\t")
    unique_ratio = len({word.lower() for word in words}) / max(1, len(words))
    warnings = []
    if len(words) < 40:
        warnings.append("very_short_text")
    if replacement_count:
        warnings.append("replacement_characters")
    if control_count:
        warnings.append("control_characters")
    if unique_ratio < 0.12 and len(words) >= 40:
        warnings.append("low_vocabulary_diversity")
    return {
        "word_count": len(words),
        "character_count": len(text),
        "unique_word_ratio": round(unique_ratio, 4),
        "replacement_character_count": replacement_count,
        "control_character_count": control_count,
        "warnings": warnings,
        "assessment": "needs_attention" if warnings else "basic_checks_clear",
        "meaning": "Mechanical signals only; not a truth, safety, licence, or quality verdict.",
    }


def build_knowledge_exposure(
    crawl_manifest_path: str | Path,
    *,
    output_dir: str | Path,
    source_profiles_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a broad, no-page-by-page-approval exposure ledger from a crawl."""
    manifest_path = Path(crawl_manifest_path).resolve(strict=True)
    root = manifest_path.parent.resolve(strict=True)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise KnowledgeExposureError(f"Cannot read crawl manifest: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("crawler") != "aurora_knowledge_ocean_crawler_v1":
        raise KnowledgeExposureError("Input is not a recognised AURORA Knowledge Ocean manifest.")
    domains = manifest.get("allowed_domains")
    declared = manifest.get("documents")
    if not isinstance(domains, list) or not isinstance(declared, list):
        raise KnowledgeExposureError("Crawl manifest is missing domains or document records.")

    profiles: dict[str, Any] = {}
    if source_profiles_path:
        try:
            profile_doc = json.loads(Path(source_profiles_path).read_text(encoding="utf-8"))
            profiles = profile_doc.get("domains", {})
            if not isinstance(profiles, dict):
                raise KnowledgeExposureError("Source profile 'domains' must be an object.")
        except (OSError, json.JSONDecodeError) as exc:
            raise KnowledgeExposureError(f"Cannot read source profiles: {exc}") from exc

    corpus_ref = manifest.get("raw_corpus_path")
    if not isinstance(corpus_ref, str):
        raise KnowledgeExposureError("Crawl manifest has no raw corpus path.")
    corpus_path = Path(corpus_ref)
    if corpus_path.is_absolute():
        corpus_path = corpus_path.resolve(strict=True)
        if not corpus_path.is_relative_to(root):
            raise KnowledgeExposureError("Raw corpus path resolves outside the crawl directory.")
    else:
        corpus_path = _safe_artifact(root, corpus_ref)
    try:
        lines = corpus_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise KnowledgeExposureError(f"Cannot read raw corpus: {exc}") from exc

    declared_keys = {
        (item.get("url"), item.get("content_sha256")): item
        for item in declared if isinstance(item, dict)
    }
    seen: set[tuple[str, str]] = set()
    observations: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for line_no, line in enumerate(lines, 1):
        try:
            document = json.loads(line)
        except json.JSONDecodeError as exc:
            raise KnowledgeExposureError(f"Invalid corpus JSON on line {line_no}: {exc}") from exc
        if not isinstance(document, dict):
            raise KnowledgeExposureError(f"Corpus line {line_no} must be an object.")
        url = document.get("url")
        parsed = urlsplit(url if isinstance(url, str) else "")
        host = (parsed.hostname or "").lower().rstrip(".")
        if parsed.scheme not in {"http", "https"} or not host or parsed.username or parsed.password:
            raise KnowledgeExposureError(f"Unsafe source URL on corpus line {line_no}.")
        if not any(host == d or host.endswith("." + d) for d in domains if isinstance(d, str)):
            raise KnowledgeExposureError(f"Source host is outside the declared allowlist: {host}")
        if document.get("robots_allowed") is not True:
            raise KnowledgeExposureError(f"Missing robots permission receipt on line {line_no}.")
        text = document.get("text")
        if not isinstance(text, str) or not text.strip():
            raise KnowledgeExposureError(f"Empty source text on line {line_no}.")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        key = (url, digest)
        if digest != document.get("content_sha256") or key not in declared_keys or key in seen:
            raise KnowledgeExposureError(f"Hash, manifest, or duplicate mismatch on line {line_no}.")
        seen.add(key)
        declared_item = declared_keys[key]
        relative = document.get("staged_text_path") or declared_item.get("staged_text_path")
        artifact = _safe_artifact(root, relative)
        if artifact.read_bytes() != text.encode("utf-8"):
            raise KnowledgeExposureError(f"Staged bytes mismatch on line {line_no}.")

        profile = _profile_for(host, profiles)
        source_type = str(profile.get("source_type", "unclassified"))
        privacy_flags = _privacy_flags(text)
        content_labels = _classify_content(text, source_type)
        topic_terms = _topic_terms(text)
        observation_id = "obs-" + hashlib.sha256((url + "\n" + digest).encode("utf-8")).hexdigest()[:24]
        sentences = [part.strip() for part in _SENTENCES.split(text) if len(part.strip()) >= 30]
        observations.append({
            "observation_id": observation_id,
            "source": {
                "url": url, "host": host, "title": document.get("title", ""),
                "fetched_at": document.get("fetched_at"), "crawl_depth": document.get("crawl_depth"),
                "source_type": source_type,
                "evidence_role": profile.get("evidence_role", "unknown"),
                "source_profiled": bool(profile),
            },
            "content": {
                "sha256": digest,
                "artifact_ref": str(artifact.relative_to(root)),
                "media_type": document.get("content_type", "text/html"),
                "sentence_count": len(sentences),
                "statement_samples": sentences[:12],
            },
            "classification": {
                "labels": content_labels,
                "topic_terms": topic_terms,
                "quality_signals": _quality_signals(text),
                "privacy_flags": privacy_flags,
            },
            "epistemic_status": {
                "claim_status": "source_assertions_not_verified",
                "truth_status": "unassessed",
                "confidence": None,
                "contradictions": [],
                "preserve_as_counterevidence": True,
            },
            "learning_routes": {
                "exposure": "quarantined_privacy_review" if privacy_flags else "available_for_retrieval_and_analysis",
                "page_by_page_human_approval_required_for_exposure": False,
                "training_eligibility": "not_assessed",
                "weight_update_allowed": False,
                "rights_review_required_before_training": True,
            },
        })
        counts.update(content_labels)
    if len(observations) != len(declared):
        raise KnowledgeExposureError("Raw corpus and crawl manifest document counts do not match.")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    ledger_path = output / "knowledge-exposure-ledger.jsonl"
    with ledger_path.open("w", encoding="utf-8") as handle:
        for observation in observations:
            handle.write(json.dumps(observation, ensure_ascii=False, sort_keys=True) + "\n")
    report = {
        "schema_version": 1,
        "pipeline": "AURORA_AUTOMATIC_KNOWLEDGE_EXPOSURE_V1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "observation_count": len(observations),
        "available_for_exposure": sum(o["learning_routes"]["exposure"] == "available_for_retrieval_and_analysis" for o in observations),
        "quarantined_for_privacy_review": sum(o["learning_routes"]["exposure"] == "quarantined_privacy_review" for o in observations),
        "content_label_counts": dict(sorted(counts.items())),
        "ledger_path": str(ledger_path),
        "human_approval_required_for_each_page": False,
        "truth_verification_claimed": False,
        "training_started": False,
        "weights_changed": False,
        "policy": [
            "Collect and organise permitted public observations without treating them as true.",
            "Preserve disagreement, low-quality material, and counterevidence as attributed observations.",
            "Quarantine obvious personal-data and credential patterns from normal retrieval.",
            "Use separate rights, privacy, safety, and evaluation controls before any weight update.",
        ],
        "limitations": [
            "Content labels and quality signals are heuristic, not semantic understanding.",
            "Statement samples are source text, not independently verified facts.",
            "Source profiles describe source type and evidence role, not guaranteed reliability or training rights.",
            "This stage does not train the model or grant permission to use third-party works for training.",
        ],
    }
    (output / "knowledge-exposure-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
