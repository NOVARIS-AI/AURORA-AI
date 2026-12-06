"""Bounded metadata-only discovery for arXiv and Europe PMC.

No abstracts, article bodies, PDFs, or supplementary files are downloaded.
Per-record reuse rights remain unresolved until the exact version/item is assessed.
"""
from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

UA = "AURORA-KnowledgeOcean/1.0 (metadata-only research discovery; https://github.com/NOVARIS-AI/AURORA-AI)"
MAX_RESPONSE_BYTES = 3_000_000
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"


def _read(url: str, allowed_hosts: set[str]) -> bytes:
    from urllib.parse import urlparse
    if (urlparse(url).scheme != "https" or urlparse(url).hostname not in allowed_hosts):
        raise ValueError("Research metadata adapter blocked a non-allowlisted URL")
    request = Request(url, headers={"User-Agent": UA, "Accept": "application/atom+xml, application/json"})
    with urlopen(request, timeout=25) as response:
        body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise ValueError("Research metadata response exceeded 3 MB cap")
    return body


def _topic_terms(topic: str) -> list[str]:
    terms = re.findall(r"[A-Za-z0-9][A-Za-z0-9+.-]{1,}", str(topic))[:8]
    return terms


def collect_arxiv_metadata(output_dir: str | Path, topics: list[str], max_per_topic: int = 5) -> dict[str, Any]:
    if not 1 <= max_per_topic <= 20:
        raise ValueError("max_per_topic must be between 1 and 20")
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for index, topic in enumerate([str(x).strip() for x in topics if str(x).strip()][:20]):
        terms = _topic_terms(topic)
        if not terms:
            continue
        query = " AND ".join(f"all:{term}" for term in terms)
        try:
            url = "https://export.arxiv.org/api/query?" + urlencode({
                "search_query": query, "start": 0, "max_results": max_per_topic,
                "sortBy": "relevance", "sortOrder": "descending"
            })
            root = ET.fromstring(_read(url, {"export.arxiv.org"}))
            for entry in root.findall(f"{ATOM}entry"):
                raw_id = (entry.findtext(f"{ATOM}id") or "").strip()
                if not raw_id:
                    continue
                title = " ".join((entry.findtext(f"{ATOM}title") or "").split())
                authors = [
                    (author.findtext(f"{ATOM}name") or "").strip()
                    for author in entry.findall(f"{ATOM}author")
                ]
                categories = [x.attrib.get("term", "") for x in entry.findall(f"{ATOM}category")]
                primary = entry.find(f"{ARXIV}primary_category")
                rows.append({
                    "source_id": raw_id,
                    "provider": "arxiv",
                    "title": title,
                    "authors": [x for x in authors if x][:40],
                    "published": entry.findtext(f"{ATOM}published"),
                    "updated": entry.findtext(f"{ATOM}updated"),
                    "doi": (entry.findtext(f"{ARXIV}doi") or "").strip() or None,
                    "categories": categories[:30],
                    "primary_category": primary.attrib.get("term") if primary is not None else None,
                    "landing_url": raw_id.replace("http://", "https://", 1),
                    "search_topic": topic,
                    "metadata_only": True,
                    "abstract_fetched": False,
                    "full_text_fetched": False,
                    "version_specific_rights_check_required": True,
                    "modality": "text",
                    "knowledge_status": "preprint_metadata_not_peer_review_or_claim_verification",
                    "training_status": "not_assessed_not_approved",
                    "retrieved_at": datetime.now(timezone.utc).isoformat()
                })
        except Exception as exc:
            errors.append({"provider": "arxiv", "topic": topic, "error": str(exc)[:400]})
        # arXiv asks clients to wait three seconds between consecutive API calls.
        if index < min(len(topics), 20) - 1:
            time.sleep(3.0)
    unique = {(r["provider"], r["source_id"]): r for r in rows}
    rows = list(unique.values())
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "arxiv-metadata.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    report = {
        "provider": "arxiv", "metadata_records": len(rows), "errors": errors,
        "abstract_fetched": False, "full_text_fetched": False,
        "training_approved": False, "training_started": False, "output": str(path),
        "rights_note": "arXiv hosting and API access do not grant a blanket training licence; check the exact article version and notices."
    }
    (out / "arxiv-metadata-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def collect_europe_pmc_metadata(output_dir: str | Path, topics: list[str], max_per_topic: int = 5) -> dict[str, Any]:
    if not 1 <= max_per_topic <= 20:
        raise ValueError("max_per_topic must be between 1 and 20")
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for topic in [str(x).strip() for x in topics if str(x).strip()][:20]:
        try:
            url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urlencode({
                "query": f"({topic}) AND OPEN_ACCESS:Y AND IN_EPMC:Y", "format": "json", "resultType": "core", "pageSize": max_per_topic
            })
            data = json.loads(_read(url, {"www.ebi.ac.uk"}).decode("utf-8"))
            for item in (data.get("resultList") or {}).get("result", []):
                source = str(item.get("source") or "")
                item_id = str(item.get("id") or "")
                if not source or not item_id:
                    continue
                pmcid = item.get("pmcid")
                landing = (f"https://europepmc.org/article/PMC/{pmcid}" if pmcid
                           else f"https://europepmc.org/article/{source}/{item_id}")
                rows.append({
                    "source_id": f"europepmc:{source}:{item_id}",
                    "provider": "europe_pmc",
                    "title": item.get("title"),
                    "authors": [x.strip() for x in str(item.get("authorString") or "").split(",") if x.strip()][:40],
                    "doi": item.get("doi"),
                    "pmid": item.get("pmid"),
                    "pmcid": pmcid,
                    "publication_year": item.get("pubYear"),
                    "journal": item.get("journalTitle"),
                    "is_open_access": str(item.get("isOpenAccess") or "").upper() == "Y",
                    "in_europe_pmc_full_text": str(item.get("inEPMC") or "").upper() == "Y",
                    "item_license": item.get("license"),
                    "license_metadata_source": "Europe PMC core result; must still match article XML licence before staging",
                    "landing_url": landing,
                    "search_topic": topic,
                    "metadata_only": True,
                    "abstract_fetched": False,
                    "full_text_fetched": False,
                    "item_level_license_check_required": True,
                    "modality": "text",
                    "knowledge_status": "biomedical_publication_metadata_not_claim_verification",
                    "training_status": "not_assessed_not_approved",
                    "retrieved_at": datetime.now(timezone.utc).isoformat()
                })
        except Exception as exc:
            errors.append({"provider": "europe_pmc", "topic": topic, "error": str(exc)[:400]})
        time.sleep(0.3)
    unique = {(r["provider"], r["source_id"]): r for r in rows}
    rows = list(unique.values())
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "europe-pmc-metadata.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    report = {
        "provider": "europe_pmc", "metadata_records": len(rows), "errors": errors,
        "abstract_fetched": False, "full_text_fetched": False,
        "training_approved": False, "training_started": False, "output": str(path),
        "rights_note": "Search is restricted to Europe PMC open-access full-text records, but open-access status is not itself a training licence; exact item and XML licence matching plus later rights/privacy review remain mandatory."
    }
    (out / "europe-pmc-metadata-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
