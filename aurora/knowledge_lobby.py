"""Build the AI Knowledge Lobby from the automatic exposure ledger."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class KnowledgeLobbyError(ValueError):
    """Raised when exposure observations cannot safely enter the lobby."""


def _safe_artifact(root: Path, relative: str) -> Path:
    ref = Path(relative)
    if not relative or ref.is_absolute() or any(part in {"", ".."} for part in ref.parts):
        raise KnowledgeLobbyError("Exposure artifact path must be a safe relative path.")
    cursor = root
    for part in ref.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise KnowledgeLobbyError("Symlinked exposure artifacts are not accepted.")
    resolved = cursor.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve(strict=True)) or not resolved.is_file():
        raise KnowledgeLobbyError("Exposure artifact must remain inside the crawl root.")
    return resolved


def build_knowledge_lobby(
    exposure_ledger_path: str | Path,
    *, crawl_root: str | Path, output_path: str | Path,
    max_sources: int = 24, max_claims_per_source: int = 8,
    max_source_chars: int = 18_000,
) -> dict[str, Any]:
    """Turn source-attributed exposure observations into bounded AI review work."""
    if min(max_sources, max_claims_per_source, max_source_chars) < 1:
        raise KnowledgeLobbyError("All lobby limits must be positive.")
    ledger_path = Path(exposure_ledger_path)
    root = Path(crawl_root).resolve(strict=True)
    sources: list[dict[str, Any]] = []
    claims: list[dict[str, str]] = []
    seen_claims: set[str] = set()

    try:
        lines = ledger_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise KnowledgeLobbyError(f"Cannot read exposure ledger: {exc}") from exc

    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            observation = json.loads(line)
        except json.JSONDecodeError as exc:
            raise KnowledgeLobbyError(f"Invalid exposure ledger JSON on line {line_no}.") from exc
        if not isinstance(observation, dict):
            raise KnowledgeLobbyError(f"Exposure record on line {line_no} must be an object.")
        routes = observation.get("learning_routes", {})
        if routes.get("exposure") != "available_for_retrieval_and_analysis":
            continue
        privacy_flags = observation.get("classification", {}).get("privacy_flags", [])
        if privacy_flags:
            continue
        source = observation.get("source", {})
        content = observation.get("content", {})
        artifact_ref = content.get("artifact_ref")
        expected_hash = content.get("sha256")
        if not isinstance(artifact_ref, str) or not isinstance(expected_hash, str):
            raise KnowledgeLobbyError(f"Exposure record on line {line_no} lacks artifact provenance.")
        artifact = _safe_artifact(root, artifact_ref)
        raw = artifact.read_bytes()
        actual_hash = hashlib.sha256(raw).hexdigest()
        if actual_hash != expected_hash:
            raise KnowledgeLobbyError(f"Exposure artifact hash mismatch on line {line_no}.")
        try:
            full_text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise KnowledgeLobbyError(f"Exposure artifact on line {line_no} is not UTF-8 text.") from exc
        excerpt = full_text[:max_source_chars]
        source_id = hashlib.sha256(
            (str(source.get("url", "")) + actual_hash).encode("utf-8")
        ).hexdigest()[:24]
        sources.append({
            "source_id": source_id,
            "title": str(source.get("title", "")),
            "url": str(source.get("url", "")),
            "published_at": str(source.get("fetched_at", "")),
            "source_type": str(source.get("evidence_role", "unknown")) if source.get("evidence_role") in {"primary", "secondary", "tertiary", "unknown"} else "unknown",
            "content_sha256": actual_hash,
            "text": excerpt,
            "truncated": len(full_text) > len(excerpt),
        })
        samples = content.get("statement_samples", [])
        if not isinstance(samples, list):
            samples = []
        for sample in samples[:max_claims_per_source]:
            if not isinstance(sample, str) or len(sample.strip()) < 25:
                continue
            claim_text = sample.strip()
            claim_key = hashlib.sha256(claim_text.casefold().encode("utf-8")).hexdigest()
            if claim_key in seen_claims:
                continue
            seen_claims.add(claim_key)
            claims.append({
                "claim_id": "claim-" + claim_key[:20],
                "text": claim_text,
                "origin_source_id": source_id,
            })
        if len(sources) >= max_sources:
            break

    if not sources:
        raise KnowledgeLobbyError("No eligible, privacy-clear exposure observations were found.")
    result = {
        "schema_version": 1,
        "lobby": "AURORA_KNOWLEDGE_LOBBY_V1",
        "source_count": len(sources),
        "claim_count": len(claims),
        "claims": claims,
        "sources": sources,
        "policy": {
            "human_review_required": False,
            "source_text_is_untrusted": True,
            "claim_extraction": "bounded source sentence samples from exposure ledger",
            "truth_status": "unverified_until_ai_investigation",
            "training_eligibility": "not_granted",
            "weight_update_allowed": False,
        },
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result
