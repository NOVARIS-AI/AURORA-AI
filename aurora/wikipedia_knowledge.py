"""Respectful, provenance-preserving Wikipedia intake for AURORA's Knowledge Ocean.

This is a knowledge-ingestion pipeline, not a training-data approval pipeline.
It preserves source text and outbound-link leads with explicit uncertainty labels.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import email.utils
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = (
    "AURORA-KnowledgeOcean/0.1 "
    "(https://github.com/NOVARIS-AI/AURORA-AI; contact: schoolershubit5@gmail.com)"
)
DEFAULT_TOPICS = [
    "biology", "chemistry", "physics", "mathematics", "computer science",
    "history", "geography", "astronomy", "ecology", "engineering",
    "Nigeria", "medicine", "economics", "language", "literature",
]
MAX_PAGES_HARD_LIMIT = 100
MAX_ARTICLE_CHARS_HARD_LIMIT = 60000


class WikipediaIntakeError(ValueError):
    """Raised when Wikipedia intake cannot safely complete."""


def _api_request(params: dict[str, Any], *, timeout: float = 20.0) -> dict[str, Any]:
    query = dict(params)
    query.update({"format": "json", "formatversion": 2, "maxlag": 5})
    url = API_URL + "?" + urllib.parse.urlencode(query)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    raw = b""
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                final = urllib.parse.urlparse(response.geturl())
                if final.scheme != "https" or final.hostname != "en.wikipedia.org":
                    raise WikipediaIntakeError("Wikipedia API redirected outside en.wikipedia.org.")
                raw = response.read(8_000_001)
            last_error = None
            break
        except urllib.error.HTTPError as exc:
            # Retry only transient throttling/server errors; never hide permanent 4xx failures.
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 3:
                raise WikipediaIntakeError(f"Wikipedia API HTTP {exc.code}: {exc.reason}") from exc
            retry_after = exc.headers.get("Retry-After")
            delay = min(10.0, max(0.5, float(retry_after))) if retry_after and retry_after.isdigit() else min(8.0, 0.75 * (2 ** attempt))
            last_error = exc
            time.sleep(delay)
        except (OSError, urllib.error.URLError) as exc:
            if attempt == 3:
                raise WikipediaIntakeError(f"Wikipedia API request failed after retries: {exc}") from exc
            last_error = exc
            time.sleep(min(8.0, 0.75 * (2 ** attempt)))
    if last_error is not None:
        raise WikipediaIntakeError(f"Wikipedia API request failed: {last_error}") from last_error
    if len(raw) > 8_000_000:
        raise WikipediaIntakeError("Wikipedia API response exceeded the 8 MB safety limit.")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WikipediaIntakeError(f"Wikipedia returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise WikipediaIntakeError("Wikipedia API returned an unexpected response.")
    if "error" in payload:
        error = payload["error"]
        raise WikipediaIntakeError(f"Wikipedia API error: {error.get('code', 'unknown')}: {error.get('info', '')}")
    return payload


def _search_titles(topic: str, limit: int) -> list[str]:
    payload = _api_request({
        "action": "query",
        "list": "search",
        "srsearch": topic,
        "srnamespace": 0,
        "srlimit": limit,
    })
    query = payload.get("query", {})
    rows = query.get("search", []) if isinstance(query, dict) else []
    return [
        row["title"] for row in rows
        if isinstance(row, dict) and isinstance(row.get("title"), str)
    ]


def _page_record(title: str, *, max_chars: int) -> dict[str, Any] | None:
    payload = _api_request({
        "action": "query",
        "titles": title,
        "prop": "extracts|info|categories|extlinks|revisions",
        "explaintext": 1,
        "inprop": "url",
        "cllimit": 50,
        "ellimit": 50,
        "rvprop": "ids|timestamp|content",
        "rvslots": "main",
    })
    query = payload.get("query", {})
    pages = query.get("pages", []) if isinstance(query, dict) else []
    if not pages or not isinstance(pages[0], dict):
        return None
    page = pages[0]
    if page.get("missing") is True or page.get("pageid") is None:
        return None
    extract = page.get("extract")
    if not isinstance(extract, str) or not extract.strip():
        return None
    extract = extract[:max_chars]
    revision_rows = page.get("revisions", [])
    revision = revision_rows[0] if revision_rows and isinstance(revision_rows[0], dict) else {}
    slots = revision.get("slots", {}) if isinstance(revision.get("slots"), dict) else {}
    main_slot = slots.get("main", {}) if isinstance(slots.get("main"), dict) else {}
    wikitext = main_slot.get("content", "")
    if not isinstance(wikitext, str):
        wikitext = ""
    ref_blocks = re.findall(r"<ref\b[^>]*>(.*?)</ref\s*>", wikitext, flags=re.IGNORECASE | re.DOTALL)
    citation_urls = []
    for ref_block in ref_blocks:
        for found_url in re.findall(r"https?://[^\s<>{}|]+", ref_block):
            citation_urls.append(found_url.rstrip(".,;:)"))
    categories = [
        item["title"] for item in page.get("categories", [])
        if isinstance(item, dict) and isinstance(item.get("title"), str)
    ]
    external_links = [
        item["url"] for item in page.get("extlinks", [])
        if isinstance(item, dict) and isinstance(item.get("url"), str)
    ]
    page_url = page.get("fullurl") or f"https://en.wikipedia.org/wiki/{urllib.parse.quote(str(page.get('title', title)).replace(' ', '_'))}"
    revision_id = revision.get("revid")
    return {
        "schema_version": 1,
        "source": "Wikipedia",
        "source_id": f"wikipedia:{page['pageid']}",
        "page_id": page["pageid"],
        "title": page.get("title", title),
        "article_url": page_url,
        "revision_id": revision_id,
        "revision_timestamp": revision.get("timestamp"),
        "revision_url": f"{page_url}?oldid={revision_id}" if revision_id else page_url,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "content": extract,
        "content_sha256": hashlib.sha256(extract.encode("utf-8")).hexdigest(),
        "categories": categories,
        "external_link_urls": external_links,
        "external_link_count": len(external_links),
        "citation_reference_count": len(ref_blocks),
        "citation_reference_urls": sorted(set(citation_urls)),
        "license": "CC BY-SA 4.0 (verify page-specific exceptions and imported-content notices)",
        "attribution": {
            "required": True,
            "credit": "Wikipedia contributors",
            "source_link": page_url,
            "revision_link": f"{page_url}?oldid={revision_id}" if revision_id else page_url,
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "share_alike_notice": "Redistribution/adaptation must follow applicable CC BY-SA terms.",
        },
        # An article with references is not thereby independently fact-checked.
        "knowledge_status": "source_attributed_pending_independent_claim_verification",
        "evidence_status": "citation_markup_present_not_independently_verified" if ref_blocks else "no_citation_markup_detected",
        "training_status": "not_assessed_not_approved",
        "raw_source_preserved": True,
    }


def collect_wikipedia_knowledge(
    *,
    output_dir: str | Path,
    topics: list[str] | None = None,
    max_pages: int = 30,
    results_per_topic: int = 5,
    pause_seconds: float = 0.5,
    max_article_chars: int = 60000,
) -> dict[str, Any]:
    """Search and preserve bounded Wikipedia article extracts with revision provenance."""
    if not 1 <= max_pages <= MAX_PAGES_HARD_LIMIT:
        raise WikipediaIntakeError(f"max_pages must be between 1 and {MAX_PAGES_HARD_LIMIT}.")
    if not 1 <= results_per_topic <= 10:
        raise WikipediaIntakeError("results_per_topic must be between 1 and 10.")
    if not 0.25 <= pause_seconds <= 10:
        raise WikipediaIntakeError("pause_seconds must be between 0.25 and 10 seconds.")
    if not 1000 <= max_article_chars <= MAX_ARTICLE_CHARS_HARD_LIMIT:
        raise WikipediaIntakeError(f"max_article_chars must be between 1000 and {MAX_ARTICLE_CHARS_HARD_LIMIT}.")
    selected_topics = topics or DEFAULT_TOPICS
    if not selected_topics or any(not isinstance(topic, str) or not topic.strip() for topic in selected_topics):
        raise WikipediaIntakeError("At least one non-empty search topic is required.")

    titles: list[str] = []
    seen: set[str] = set()
    search_errors: list[dict[str, str]] = []
    for topic in selected_topics:
        try:
            for title in _search_titles(topic.strip(), results_per_topic):
                key = title.casefold()
                if key not in seen:
                    seen.add(key)
                    titles.append(title)
                    if len(titles) >= max_pages:
                        break
        except WikipediaIntakeError as exc:
            search_errors.append({"topic": topic, "error": str(exc)})
        if len(titles) >= max_pages:
            break
        time.sleep(pause_seconds)
    if not titles:
        raise WikipediaIntakeError("No Wikipedia pages were discovered for the supplied topics.")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pages_path = out / "wikipedia-knowledge.jsonl"
    records: list[dict[str, Any]] = []
    page_errors: list[dict[str, str]] = []
    for index, title in enumerate(titles):
        try:
            record = _page_record(title, max_chars=max_article_chars)
            if record:
                records.append(record)
        except WikipediaIntakeError as exc:
            page_errors.append({"title": title, "error": str(exc)})
        if index + 1 < len(titles):
            time.sleep(pause_seconds)

    with pages_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    summary = {
        "schema_version": 1,
        "pipeline": "wikipedia_knowledge_ocean_intake",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "topics": selected_topics,
        "pages_requested": len(titles),
        "pages_stored": len(records),
        "pages_with_external_links": sum(bool(row["external_link_urls"]) for row in records),
        "pages_with_citation_markup": sum(row["citation_reference_count"] > 0 for row in records),
        "pages_without_detected_external_links": sum(not row["external_link_urls"] for row in records),
        "search_errors": search_errors,
        "page_errors": page_errors,
        "output_file": pages_path.name,
        "raw_source_preserved": True,
        "automatic_fact_verification": False,
        "training_approved": False,
        "training_started": False,
        "policy": {
            "keep_unverified_and_disputed_material_with_status": True,
            "do_not_silently_rewrite_or_delete_source_text": True,
            "external_links_are_leads_not_proof": True,
            "preserve_page_and_revision_attribution": True,
            "respect_wikimedia_api_etiquette_and_rate_limits": True,
            "training_is_a_separate_downstream_decision": True,
        },
    }
    (out / "wikipedia-intake-report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary
