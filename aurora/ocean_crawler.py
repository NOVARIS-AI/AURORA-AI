"""Permission-aware, bounded web crawler for AURORA's Knowledge Ocean.

The crawler only stages public HTML from an explicit host allowlist. It obeys
robots.txt, stays on allowed hosts, rate-limits requests, and never grants
AAIA approval or training eligibility.
"""
from __future__ import annotations

import hashlib
import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.robotparser
import urllib.request
from datetime import datetime, timezone
from html.parser import HTMLParser
from ipaddress import ip_address
from pathlib import Path
from typing import Any


class OceanCrawlError(ValueError):
    """Raised when crawler configuration or source access is unsafe."""


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.links: list[str] = []
        self.title_parts: list[str] = []
        self._in_title = False
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_map = dict(attrs)
        if tag == "title":
            self._in_title = True
        if tag in {"script", "style", "noscript", "svg", "nav", "footer", "header"}:
            self._skip_depth += 1
        if tag == "a" and attrs_map.get("href"):
            self.links.append(str(attrs_map["href"]))

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in {"script", "style", "noscript", "svg", "nav", "footer", "header"} and self._skip_depth:
            self._skip_depth -= 1
        if tag in {"p", "div", "article", "section", "li", "h1", "h2", "h3", "br"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if not self._skip_depth:
            value = " ".join(data.split())
            if value:
                self.parts.append(value)

    @property
    def text(self) -> str:
        return "\n".join(line.strip() for line in " ".join(self.parts).splitlines() if line.strip())


def _host_allowed(host: str, allowed_domains: set[str]) -> bool:
    host = host.rstrip(".").lower()
    return any(host == domain or host.endswith("." + domain) for domain in allowed_domains)


def _validate_public_http_url(url: str, allowed_domains: set[str]) -> str:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise OceanCrawlError(f"Only absolute HTTP(S) URLs are allowed: {url}")
    if parsed.username or parsed.password:
        raise OceanCrawlError("URLs containing embedded credentials are not allowed.")
    host = parsed.hostname.rstrip(".").lower()
    if not _host_allowed(host, allowed_domains):
        raise OceanCrawlError(f"Host is outside the explicit allowlist: {host}")
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))}
    except OSError as exc:
        raise OceanCrawlError(f"Could not resolve host {host}: {exc}") from exc
    for address in addresses:
        ip = ip_address(address)
        if not ip.is_global:
            raise OceanCrawlError(f"Refusing non-public network destination: {host}")
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path or "/", parsed.query, ""))


def _read_url(url: str, *, max_bytes: int, timeout: float) -> tuple[bytes, str]:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "AURORA-KnowledgeCrawler/0.1 (+https://github.com/NOVARIS-AI/AURORA-AI; respectful research crawler)",
            "Accept": "text/html,application/xhtml+xml;q=0.9",
        },
    )
    opener = urllib.request.build_opener(_NoRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if content_type not in {"text/html", "application/xhtml+xml"}:
                raise OceanCrawlError(f"Skipping non-HTML content type {content_type or 'unknown'}")
            data = response.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise OceanCrawlError(f"Response exceeded the {max_bytes}-byte page limit.")
            charset = response.headers.get_content_charset() or "utf-8"
            return data, charset
    except urllib.error.HTTPError as exc:
        raise OceanCrawlError(f"HTTP {exc.code} while fetching {url}") from exc
    except urllib.error.URLError as exc:
        raise OceanCrawlError(f"Network error while fetching {url}: {exc.reason}") from exc


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        raise OceanCrawlError(f"Redirect blocked; add the destination host explicitly and review it first: {newurl}")


def _robots_allowed(url: str, cache: dict[str, urllib.robotparser.RobotFileParser], *, timeout: float, max_bytes: int) -> bool:
    parsed = urllib.parse.urlsplit(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin not in cache:
        robots_url = origin + "/robots.txt"
        parser = urllib.robotparser.RobotFileParser()
        parser.set_url(robots_url)
        try:
            request = urllib.request.Request(
                robots_url,
                headers={"User-Agent": "AURORA-KnowledgeCrawler/0.1", "Accept": "text/plain,*/*;q=0.1"},
            )
            opener = urllib.request.build_opener(_NoRedirect())
            with opener.open(request, timeout=timeout) as response:
                raw = response.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise OceanCrawlError("robots.txt exceeded the configured byte limit.")
            parser.parse(raw.decode("utf-8", errors="replace").splitlines())
        except (OSError, urllib.error.URLError, OceanCrawlError):
            # Fail closed: if robots policy cannot be read, do not crawl this host.
            parser.parse(["User-agent: *", "Disallow: /"])
        cache[origin] = parser
    return cache[origin].can_fetch("AURORA-KnowledgeCrawler", url)


def crawl_knowledge_ocean(
    seed_urls: list[str],
    allowed_domains: list[str],
    output_dir: str | Path,
    *,
    max_pages: int = 20,
    max_depth: int = 1,
    delay_seconds: float = 2.0,
    max_page_bytes: int = 1_000_000,
    timeout_seconds: float = 15.0,
) -> dict[str, Any]:
    """Crawl bounded, robots-permitted HTML and save raw source records for AAIA review."""
    domains = {domain.strip().lower().rstrip(".") for domain in allowed_domains if domain.strip()}
    if not seed_urls or not domains:
        raise OceanCrawlError("At least one seed URL and one explicit allowed domain are required.")
    if max_pages < 1 or max_pages > 500 or max_depth < 0 or max_depth > 5:
        raise OceanCrawlError("Use max_pages 1–500 and max_depth 0–5.")
    if delay_seconds < 1.0:
        raise OceanCrawlError("Request delay must be at least one second.")
    if max_page_bytes < 1024 or timeout_seconds <= 0:
        raise OceanCrawlError("Page byte limit must be at least 1024 and timeout must be positive.")

    queue: list[tuple[str, int]] = []
    for seed in seed_urls:
        queue.append((_validate_public_http_url(seed.strip(), domains), 0))
    visited: set[str] = set()
    robots_cache: dict[str, urllib.robotparser.RobotFileParser] = {}
    documents: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    last_request = 0.0

    while queue and len(documents) < max_pages:
        url, depth = queue.pop(0)
        if url in visited:
            continue
        visited.add(url)
        try:
            safe_url = _validate_public_http_url(url, domains)
            if not _robots_allowed(safe_url, robots_cache, timeout=timeout_seconds, max_bytes=max_page_bytes):
                skipped.append({"url": safe_url, "reason": "blocked_by_robots_txt"})
                continue
            wait = delay_seconds - (time.monotonic() - last_request)
            if last_request and wait > 0:
                time.sleep(wait)
            raw, charset = _read_url(safe_url, max_bytes=max_page_bytes, timeout=timeout_seconds)
            last_request = time.monotonic()
            html = raw.decode(charset, errors="replace")
            parser = _TextExtractor()
            parser.feed(html)
            text = parser.text.strip()
            if not text:
                skipped.append({"url": safe_url, "reason": "no_extractable_text"})
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            documents.append({
                "url": safe_url,
                "host": urllib.parse.urlsplit(safe_url).hostname,
                "title": " ".join(" ".join(parser.title_parts).split()),
                "fetched_at": datetime.now(timezone.utc).isoformat(),
                "content_sha256": digest,
                "text": text,
                "crawl_depth": depth,
                "content_type": "text/html",
                "robots_allowed": True,
                "review_status": "raw_pending_aaia",
                "training_eligible": False,
            })
            if depth < max_depth:
                for href in parser.links:
                    absolute = urllib.parse.urljoin(safe_url, href)
                    try:
                        candidate = _validate_public_http_url(absolute, domains)
                    except OceanCrawlError:
                        continue
                    if candidate not in visited:
                        queue.append((candidate, depth + 1))
        except OceanCrawlError as exc:
            skipped.append({"url": url, "reason": str(exc)})

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    pages_dir = destination / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    for document in documents:
        relative_path = Path("pages") / f"{document['content_sha256']}.txt"
        page_path = destination / relative_path
        page_path.write_text(document["text"], encoding="utf-8")
        document["staged_text_path"] = relative_path.as_posix()

    corpus_path = destination / "raw-ocean-corpus.jsonl"
    with corpus_path.open("w", encoding="utf-8") as handle:
        for document in documents:
            handle.write(json.dumps(document, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "schema_version": 1,
        "crawler": "aurora_knowledge_ocean_crawler_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "allowed_domains": sorted(domains),
        "seed_urls": seed_urls,
        "limits": {"max_pages": max_pages, "max_depth": max_depth, "delay_seconds": delay_seconds, "max_page_bytes": max_page_bytes},
        "document_count": len(documents),
        "skipped_count": len(skipped),
        "documents": [{key: doc[key] for key in ("url", "host", "title", "content_sha256", "fetched_at", "crawl_depth", "staged_text_path", "review_status", "training_eligible")} for doc in documents],
        "skipped": skipped,
        "raw_corpus_path": str(corpus_path.resolve()),
        "next_stage": "AAIA review is mandatory; crawler output is not approved knowledge and cannot be trained directly.",
    }
    (destination / "crawl-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
