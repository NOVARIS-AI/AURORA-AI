"""Bounded multilingual full-text intake from Wikibooks.

Wikibooks content is generally published under CC BY-SA/GFDL, but this adapter
records the project-level notice only. Page-level exceptions, attribution,
privacy, and training scope remain pending; nothing is training-approved.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

USER_AGENT = "AURORA-KnowledgeOcean/1.0 (https://github.com/NOVARIS-AI/AURORA-AI)"
LANGUAGES = ("en", "es", "fr", "de", "pt", "sw", "ar", "zh", "hi", "ja", "ko", "id")
MAX_RESPONSE_BYTES = 2_000_000
MAX_CONTENT_BYTES = 80_000
MAX_TOTAL_BYTES = 1_500_000


def _api_json(url: str) -> dict[str, Any]:
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(request, timeout=30) as response:
        raw = response.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("Wikibooks API response exceeded 2 MB cap")
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Unexpected Wikibooks API response")
    return payload


def _plain_text(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"\[\[(?:File|Image):[^\]]+\]\]", " ", value, flags=re.I)
    value = re.sub(r"\[\[[^]|]+\|([^]]+)\]\]", r"\1", value)
    value = value.replace("[[", "").replace("]]", "")
    value = re.sub(r"\{\{[^{}]*\}\}", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def collect_wikibooks(
    output_dir: str | Path,
    *,
    topics: list[str],
    languages: tuple[str, ...] = LANGUAGES,
    per_topic_language: int = 3,
    pause_seconds: float = 0.5,
) -> dict[str, Any]:
    if not topics or any(not isinstance(t, str) or not t.strip() or len(t) > 120 for t in topics):
        raise ValueError("topics must be a non-empty list of short strings")
    if not 1 <= per_topic_language <= 5:
        raise ValueError("per_topic_language must be between 1 and 5")
    if any(not re.fullmatch(r"[a-z]{2,3}", lang) for lang in languages):
        raise ValueError("invalid language project code")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    seen: set[str] = set()
    total_bytes = 0
    source_reports: list[dict[str, Any]] = []

    for lang in languages:
        endpoint = f"https://{lang}.wikibooks.org/w/api.php"
        language_records = 0
        for topic in topics:
            if total_bytes >= MAX_TOTAL_BYTES:
                break
            params = urlencode({
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "generator": "search",
                "gsrsearch": topic,
                "gsrnamespace": "0",
                "gsrlimit": str(per_topic_language),
                "prop": "extracts|info|revisions",
                "explaintext": "1",
                "exsectionformat": "plain",
                "inprop": "url",
                "rvprop": "ids|timestamp",
            })
            try:
                payload = _api_json(f"{endpoint}?{params}")
                pages = payload.get("query", {}).get("pages", [])
                if not isinstance(pages, list):
                    raise ValueError("Wikibooks response did not contain a page list")
                for page in pages:
                    if not isinstance(page, dict):
                        continue
                    title = str(page.get("title") or "").strip()
                    content = _plain_text(str(page.get("extract") or ""))
                    page_id = page.get("pageid")
                    revision = (page.get("revisions") or [{}])[0]
                    if not title or not content or len(content.encode("utf-8")) < 300:
                        continue
                    encoded = content.encode("utf-8")
                    if len(encoded) > MAX_CONTENT_BYTES or total_bytes + len(encoded) > MAX_TOTAL_BYTES:
                        continue
                    digest = hashlib.sha256(encoded).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    records.append({
                        "schema_version": 1,
                        "provider": "wikibooks_multilingual",
                        "source": f"{lang}.Wikibooks",
                        "source_id": f"wikibooks:{lang}:{page_id}:{revision.get('revid', '')}",
                        "title": title,
                        "source_url": page.get("fullurl") or f"https://{lang}.wikibooks.org/wiki/{title.replace(' ', '_')}",
                        "content": content,
                        "content_sha256": digest,
                        "language": lang,
                        "query_topic": topic,
                        "page_id": page_id,
                        "revision_id": revision.get("revid"),
                        "revision_timestamp": revision.get("timestamp"),
                        "license": "CC-BY-SA-4.0_OR_GFDL_PROJECT_DEFAULT",
                        "license_url": "https://www.wikimedia.org/wiki/Terms_of_Use",
                        "rights_status": "project_default_notice_only_page_level_exceptions_and_training_scope_unreviewed",
                        "attribution": f"{lang}.Wikibooks, page {title}; retain page and revision attribution",
                        "privacy_status": "automated_pattern_screen_pending",
                        "truth_status": "unverified",
                        "quality_status": "unknown",
                        "safety_status": "unknown",
                        "content_format": "MediaWiki_plaintext_extract",
                        "metadata_only": False,
                        "full_text_fetched": True,
                        "training_status": "not_assessed_not_approved",
                        "training_approved": False,
                    })
                    total_bytes += len(encoded)
                    language_records += 1
            except Exception as exc:
                errors.append({"language": lang, "topic": topic, "error": str(exc)[:240]})
            time.sleep(max(0.0, min(pause_seconds, 5.0)))
        source_reports.append({"language": lang, "records": language_records})

    data_path = out / "wikibooks-knowledge.jsonl"
    data_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records),
        encoding="utf-8",
    )
    report = {
        "provider": "wikibooks_multilingual",
        "languages": list(languages),
        "topics_requested": topics,
        "records": len(records),
        "bytes": total_bytes,
        "source_reports": source_reports,
        "errors": errors,
        "full_text_fetched": True,
        "training_approved": False,
        "limitations": [
            "Search results are bounded discovery samples, not complete books or project dumps.",
            "Wikibooks project-level licence notices do not resolve page-level exceptions.",
            "Attribution, privacy, quality, safety, and model-training scope remain separate reviews.",
        ],
    }
    (out / "wikibooks-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
