"""Convert raw Knowledge Ocean output into a curated ADIPE manifest.

This bridge preserves source provenance and exact bytes. It does not decide
whether a website's content is licensed for model training or approve anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


class OceanBridgeError(ValueError):
    """Raised when Knowledge Ocean output cannot safely enter ADIPE."""


def _inside(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise OceanBridgeError("A staged artifact path is missing.")
    path = Path(relative)
    if path.is_absolute() or any(part in {"..", ""} for part in path.parts):
        raise OceanBridgeError("Staged artifact paths must be safe relative paths.")
    cursor = root
    for part in path.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise OceanBridgeError("Symlinked Knowledge Ocean artifacts are not accepted.")
    resolved = cursor.resolve(strict=True)
    if not resolved.is_relative_to(root.resolve(strict=True)) or not resolved.is_file():
        raise OceanBridgeError("Staged artifact must be a regular file inside the crawl directory.")
    return resolved


def _allowed_host(host: str, domains: list[str]) -> bool:
    normalized = host.rstrip(".").lower()
    return any(normalized == item or normalized.endswith("." + item) for item in domains)


def convert_ocean_crawl_to_manifest(
    crawl_manifest_path: str | Path,
    *,
    output_manifest_path: str | Path,
) -> dict[str, Any]:
    """Build a modality manifest from crawler output after rechecking all hashes."""
    crawl_path = Path(crawl_manifest_path).resolve(strict=True)
    root = crawl_path.parent
    try:
        crawl = json.loads(crawl_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise OceanBridgeError(f"Cannot read crawl manifest: {exc}") from exc
    if not isinstance(crawl, dict) or crawl.get("crawler") != "aurora_knowledge_ocean_crawler_v1":
        raise OceanBridgeError("Input is not a recognised AURORA Knowledge Ocean crawl manifest.")
    domains = crawl.get("allowed_domains")
    declared = crawl.get("documents")
    if not isinstance(domains, list) or not domains or not isinstance(declared, list):
        raise OceanBridgeError("Crawl manifest is missing allowed_domains or documents.")
    try:
        corpus_relative = Path(crawl["raw_corpus_path"])
        if corpus_relative.is_absolute():
            corpus_path = corpus_relative.resolve(strict=True)
            if not corpus_path.is_relative_to(root):
                raise OceanBridgeError("Raw corpus path resolves outside the crawl directory.")
        else:
            corpus_path = _inside(root, crawl["raw_corpus_path"])
        lines = corpus_path.read_text(encoding="utf-8").splitlines()
    except (KeyError, OSError, UnicodeDecodeError) as exc:
        raise OceanBridgeError(f"Cannot read raw ocean corpus: {exc}") from exc

    declared_by_key = {
        (item.get("url"), item.get("content_sha256")): item
        for item in declared if isinstance(item, dict)
    }
    records: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for line_number, line in enumerate(lines, 1):
        try:
            document = json.loads(line)
        except json.JSONDecodeError as exc:
            raise OceanBridgeError(f"Invalid corpus JSON on line {line_number}: {exc}") from exc
        if not isinstance(document, dict):
            raise OceanBridgeError(f"Corpus line {line_number} must contain an object.")
        url = document.get("url")
        parsed = urlsplit(url if isinstance(url, str) else "")
        host = (parsed.hostname or "").rstrip(".").lower()
        if parsed.scheme not in {"http", "https"} or not host or parsed.username or parsed.password:
            raise OceanBridgeError(f"Corpus line {line_number} has an unsafe source URL.")
        if not _allowed_host(host, domains):
            raise OceanBridgeError(f"Corpus source host is not in the crawl allowlist: {host}")
        if document.get("robots_allowed") is not True:
            raise OceanBridgeError(f"Corpus line {line_number} lacks a robots-allowed receipt.")
        if document.get("review_status") != "raw_pending_aaia" or document.get("training_eligible") is not False:
            raise OceanBridgeError(f"Corpus line {line_number} has an unexpected review or eligibility status.")
        text = document.get("text")
        if not isinstance(text, str) or not text.strip():
            raise OceanBridgeError(f"Corpus line {line_number} contains no usable extracted text.")
        raw = text.encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        if digest != document.get("content_sha256"):
            raise OceanBridgeError(f"Corpus text hash mismatch on line {line_number}.")
        key = (url, digest)
        if key not in declared_by_key or key in seen:
            raise OceanBridgeError(f"Corpus line {line_number} is absent from or duplicated in the crawl manifest.")
        seen.add(key)
        declared_item = declared_by_key[key]
        relative = document.get("staged_text_path") or declared_item.get("staged_text_path")
        artifact = _inside(root, relative)
        if artifact.read_bytes() != raw:
            raise OceanBridgeError(f"Staged text artifact does not match corpus text on line {line_number}.")
        sample_id = "ocean-" + hashlib.sha256((url + "\n" + digest).encode("utf-8")).hexdigest()[:24]
        records.append({
            "sample_id": sample_id,
            "source_id": host,
            "modality": "text",
            "artifact_ref": Path(relative).as_posix(),
            "media_type": "text/plain",
            "content_sha256": digest,
            "metadata": {"encoding": "utf-8"},
            "source_context": {
                "source_url": url,
                "source_host": host,
                "title": document.get("title", ""),
                "fetched_at": document.get("fetched_at"),
                "crawl_depth": document.get("crawl_depth"),
                "crawler": crawl.get("crawler"),
                "robots_allowed": True,
                "permission_review": "pending_human_review",
                "licence_review": "pending_human_review",
                "training_eligible": False,
            },
        })
    if len(records) != len(declared):
        raise OceanBridgeError("Raw corpus and crawl manifest document counts do not match.")
    if not records:
        raise OceanBridgeError("The crawl contains no documents to convert.")

    result = {
        "schema_version": 1,
        "origin": "aurora_knowledge_ocean",
        "source_crawl_manifest": str(crawl_path),
        "records": records,
        "approval_status": "not_approved",
        "training_eligible": False,
        "training_started": False,
        "weights_changed": False,
        "note": "Crawler permission to fetch under robots.txt is not a licence or permission to train. Every record requires independent rights, privacy, safety, quality and human review through AAIA.",
    }
    output = Path(output_manifest_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "record_count": len(records),
        "output_manifest": str(output),
        "approval_status": "not_approved",
        "training_eligible": False,
        "training_started": False,
        "weights_changed": False,
    }
