"""Cross-modal knowledge links built from text-only source records.

This module indexes metadata and references only. It never downloads or parses
image/audio/video/binary assets during the text-only Knowledge Ocean phase.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit, urlunsplit

MEDIA_EXTENSIONS = {
    ".jpg": "image", ".jpeg": "image", ".png": "image", ".gif": "image",
    ".webp": "image", ".svg": "image", ".mp3": "audio", ".wav": "audio",
    ".ogg": "audio", ".flac": "audio", ".m4a": "audio", ".mp4": "video",
    ".webm": "video", ".mov": "video", ".mkv": "video", ".mid": "music",
    ".midi": "music", ".pdf": "text_document"
}
DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi:\s*)(10\.\d{4,9}/[^\s\"<>]+)", re.I)
QID_RE = re.compile(r"(?:wikidata\.org/wiki/)(Q\d+)", re.I)


def canonical_url(value: str) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    p = urlsplit(value)
    if p.scheme.lower() not in {"http", "https"}:
        return None
    if not p.hostname:
        return None
    host = p.hostname.lower()
    path = p.path.rstrip("/") or "/"
    return urlunsplit(("https", host, path, p.query, ""))


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                yield item
            elif isinstance(item, dict):
                for key in ("url", "source_url", "href", "value"):
                    if isinstance(item.get(key), str):
                        yield item[key]
    elif isinstance(value, dict):
        for key in ("url", "source_url", "href", "value"):
            if isinstance(value.get(key), str):
                yield value[key]


def _record_urls(record: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for key in ("source_url", "url", "canonical_url", "external_links",
                "reference_urls", "references", "linked_assets", "media_urls",
                "english_wikipedia_url"):
        values.extend(_strings(record.get(key)))
    refs = record.get("reference_blocks")
    if isinstance(refs, list):
        for ref in refs:
            if isinstance(ref, dict):
                values.extend(_strings(ref))
    return list(dict.fromkeys(x for x in values if canonical_url(x)))


def _record_id(record: dict[str, Any], source: str, index: int) -> str:
    for key in ("record_id", "page_id", "entity_id", "source_id", "id"):
        value = record.get(key)
        if value is not None and str(value).strip():
            return f"{source}:{value}"
    digest = hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
    return f"{source}:{digest}:{index}"


def _modality_for_url(url: str) -> str:
    suffix = Path(urlsplit(url).path.lower()).suffix
    return MEDIA_EXTENSIONS.get(suffix, "unknown_external_resource")


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSONL: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_no}: each record must be an object")
        rows.append(value)
    return rows


def build_knowledge_graph(inputs: list[tuple[str, list[dict[str, Any]]]]) -> dict[str, Any]:
    nodes: dict[str, dict[str, Any]] = {}
    url_index: dict[str, str] = {}
    qid_index: dict[str, str] = {}
    doi_index: dict[str, str] = {}
    pending: list[tuple[str, str, str, str]] = []

    for source, records in inputs:
        for index, record in enumerate(records):
            node_id = _record_id(record, source, index)
            urls = _record_urls(record)
            primary = canonical_url(str(record.get("source_url") or record.get("url") or ""))
            node = {
                "id": node_id, "source_adapter": source,
                "source_record_id": str(record.get("source_id") or record.get("page_id") or record.get("entity_id") or record.get("id") or ""),
                "title": record.get("title") or record.get("label") or record.get("name") or "",
                "primary_url": primary, "modality": "text",
                "content_hash": record.get("content_sha256") or record.get("sha256"),
                "training_status": record.get("training_status", "not_assessed_not_approved"),
            }
            nodes[node_id] = node
            if primary:
                url_index[primary] = node_id
            blob = " ".join([str(record.get("entity_id", "")), *urls, str(record.get("doi", ""))])
            for qid in QID_RE.findall(blob):
                qid_index[qid.upper()] = node_id
            for doi in DOI_RE.findall(blob):
                doi_index[doi.rstrip(".,);").lower()] = node_id
            for url in urls:
                normalized = canonical_url(url)
                if normalized and normalized != primary:
                    pending.append((node_id, normalized, _modality_for_url(url), "source_reference"))

    edges: dict[tuple[str, str, str], dict[str, Any]] = {}
    def add_edge(src: str, dst: str, kind: str, url: str | None = None) -> None:
        key = (src, dst, kind)
        edges[key] = {"source": src, "target": dst, "relation": kind, "url": url}

    external_nodes: dict[str, str] = {}
    for src, url, modality, relation in pending:
        target = url_index.get(url)
        if target:
            add_edge(src, target, "references_record", url)
        else:
            target = external_nodes.get(url)
            if not target:
                target = "external:" + hashlib.sha256(url.encode()).hexdigest()[:20]
                external_nodes[url] = target
                nodes[target] = {
                    "id": target, "source_adapter": "reference_index",
                    "source_record_id": "", "title": "", "primary_url": url,
                    "modality": modality, "content_hash": None,
                    "training_status": "not_assessed_not_approved",
                    "metadata_only": True, "binary_fetched": False
                }
            add_edge(src, target, relation, url)

    # Join records that explicitly carry the same Wikidata QID or DOI.
    for node_id, node in list(nodes.items()):
        if node.get("source_adapter") == "reference_index":
            continue
        # QID and DOI matches are encoded by source URLs and identifiers.
        primary = node.get("primary_url") or ""
        qids = QID_RE.findall(primary)
        for qid in qids:
            other = qid_index.get(qid.upper())
            if other and other != node_id:
                add_edge(node_id, other, "same_wikidata_entity", primary)
        dois = DOI_RE.findall(primary)
        for doi in dois:
            other = doi_index.get(doi.lower())
            if other and other != node_id:
                add_edge(node_id, other, "same_doi", primary)

    return {
        "schema_version": 1,
        "modality_scope": "text_records_and_metadata_only",
        "binary_assets_downloaded": False,
        "nodes": list(nodes.values()),
        "edges": list(edges.values()),
        "summary": {
            "text_records": sum(1 for n in nodes.values() if n.get("modality") == "text"),
            "metadata_only_external_resources": sum(1 for n in nodes.values() if n.get("metadata_only")),
            "links": len(edges),
            "training_approved": False,
            "training_started": False
        }
    }


def write_graph(graph: dict[str, Any], output: str | Path) -> None:
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
