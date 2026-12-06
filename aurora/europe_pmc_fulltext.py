"""Rights-evidence-first Europe PMC full-text candidate intake.

Fetches only the Europe PMC OA full-text XML endpoint for items whose search
metadata reports an exact, supported Creative Commons licence. It independently
checks the article XML licence statement, extracts text only, screens for
obvious contact/patient identifiers, and stages candidates for external review.
It never approves training, creates training splits, or changes model weights.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

API_ROOT = "https://www.ebi.ac.uk/europepmc/webservices/rest"
USER_AGENT = "AURORA-KnowledgeOcean/1.0 (https://github.com/NOVARIS-AI/AURORA-AI)"
MAX_XML_BYTES = 8_000_000
MAX_ARTICLES = 20
SUPPORTED_LICENSES = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
}
LICENSE_ALIASES = {
    "CC0": "CC0-1.0", "CC0 1.0": "CC0-1.0", "CC0-1.0": "CC0-1.0",
    "CC BY": "CC-BY-4.0", "CC BY 4.0": "CC-BY-4.0", "CC-BY-4.0": "CC-BY-4.0",
    "CC BY-SA": "CC-BY-SA-4.0", "CC BY-SA 4.0": "CC-BY-SA-4.0",
    "CC-BY-SA-4.0": "CC-BY-SA-4.0",
}
SKIP_TAGS = {
    "ref-list", "back", "fig", "fig-group", "table-wrap", "table-wrap-group",
    "supplementary-material", "permissions", "ack", "author-notes", "fn-group",
    "glossary", "bio", "graphic", "media", "inline-graphic",
}
CONTACT_PATTERNS = (
    re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    re.compile(r"(?<!\w)(?:\+?\d[\d .()/-]{7,}\d)(?!\w)"),
    re.compile(r"(?i)\b(?:date of birth|born on|patient name|patient initials|medical record number|hospital number)\b"),
    re.compile(r"(?i)\b(?:case report|case presentation)\b.{0,180}\b(?:aged?\s+\d{1,3}|\d{1,3}[- ]year[- ]old|initials?\s+[A-Z]{1,3})\b"),
)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _read_xml(pmcid: str) -> bytes:
    if not re.fullmatch(r"PMC[1-9][0-9]{2,12}", pmcid):
        raise ValueError("Invalid PMCID")
    url = f"{API_ROOT}/{pmcid}/fullTextXML"
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/xml"})
    with urlopen(request, timeout=30) as response:
        data = response.read(MAX_XML_BYTES + 1)
    if len(data) > MAX_XML_BYTES:
        raise ValueError("Full-text XML exceeds the 8 MB response cap")
    if not data.strip():
        raise ValueError("Europe PMC returned an empty full-text response")
    upper = data[: min(len(data), 200_000)].upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise ValueError("DTD/entity declarations are not accepted")
    return data


def _parse_article_xml(data: bytes) -> ET.Element:
    if len(data) > MAX_XML_BYTES:
        raise ValueError("Full-text XML exceeds the 8 MB response cap")
    upper = data[: min(len(data), 200_000)].upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise ValueError("DTD/entity declarations are not accepted")
    return ET.fromstring(data)


def _normalise_license(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = " ".join(value.strip().upper().replace("_", "-").split())
    return LICENSE_ALIASES.get(text)


def _xml_license(xml_root: ET.Element) -> str | None:
    candidates: list[str] = []
    for node in xml_root.iter():
        name = _local(node.tag)
        if name in {"license", "license_ref"}:
            for key, value in node.attrib.items():
                if _local(key) in {"href", "license_ref"} and isinstance(value, str):
                    candidates.append(value)
            if node.text and node.text.strip().startswith("http"):
                candidates.append(node.text.strip())
            for child in node.iter():
                if child is not node and child.text and child.text.strip().startswith("http"):
                    candidates.append(child.text.strip())
    for value in candidates:
        low = value.lower().rstrip("/")
        for license_id, url in SUPPORTED_LICENSES.items():
            if low == url.lower().rstrip("/"):
                return license_id
    return None


def _extract_text(root: ET.Element) -> str:
    pieces: list[str] = []

    def walk(node: ET.Element) -> None:
        name = _local(node.tag)
        if name in SKIP_TAGS:
            return
        if name in {"article-title", "title"}:
            text = " ".join("".join(node.itertext()).split())
            if text:
                pieces.append(text)
            return
        if name == "p":
            text = " ".join("".join(node.itertext()).split())
            if text:
                pieces.append(text)
            return
        for child in list(node):
            walk(child)

    # Visit only the title, abstract and body roots once to avoid duplicate text.
    article_title = next((node for node in root.iter() if _local(node.tag) == "article-title"), None)
    if article_title is not None:
        walk(article_title)
    for node in root.iter():
        if _local(node.tag) in {"abstract", "body"}:
            walk(node)
    cleaned: list[str] = []
    for piece in pieces:
        if not cleaned or cleaned[-1] != piece:
            cleaned.append(piece)
    return "\n\n".join(cleaned).strip() + ("\n" if cleaned else "")


def _privacy_flags(text: str) -> list[str]:
    flags = []
    for index, pattern in enumerate(CONTACT_PATTERNS):
        if pattern.search(text):
            flags.append(("email_like_data", "phone_like_data", "patient_identifier_language", "case_report_personal_detail")[index])
    return flags


def _load_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Metadata line {line_no} is not a JSON object")
        rows.append(value)
    return rows


def ingest_europe_pmc_fulltext(
    metadata_path: str | Path,
    output_dir: str | Path,
    *,
    max_articles: int = 5,
    pause_seconds: float = 0.5,
) -> dict[str, Any]:
    if not 1 <= max_articles <= MAX_ARTICLES:
        raise ValueError(f"max_articles must be between 1 and {MAX_ARTICLES}")
    if not 0 <= pause_seconds <= 5:
        raise ValueError("pause_seconds must be between 0 and 5")
    output = Path(output_dir)
    candidates = output / "candidates"
    candidates.mkdir(parents=True, exist_ok=True)
    rows = _load_rows(metadata_path)
    seen: set[str] = set()
    staged: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    fetched = 0

    for row in rows:
        if fetched >= max_articles:
            break
        pmcid = row.get("pmcid")
        source_id = row.get("source_id")
        if not isinstance(pmcid, str) or not re.fullmatch(r"PMC[1-9][0-9]{2,12}", pmcid):
            rejected.append({"source_id": source_id, "reason": "missing_or_invalid_pmcid"})
            continue
        if pmcid in seen:
            continue
        seen.add(pmcid)
        if row.get("provider") != "europe_pmc" or row.get("is_open_access") is not True or row.get("in_europe_pmc_full_text") is not True:
            rejected.append({"source_id": source_id, "reason": "not_in_europe_pmc_oa_fulltext_subset"})
            continue
        metadata_license = _normalise_license(row.get("item_license"))
        if metadata_license not in SUPPORTED_LICENSES:
            rejected.append({"source_id": source_id, "reason": "metadata_license_not_in_supported_exact_allowlist"})
            continue
        try:
            xml_bytes = _read_xml(pmcid)
            fetched += 1
            root = _parse_article_xml(xml_bytes)
            article_license = _xml_license(root)
            if article_license != metadata_license:
                rejected.append({
                    "source_id": source_id,
                    "reason": "article_xml_license_missing_or_mismatched",
                    "metadata_license": metadata_license,
                    "article_xml_license": article_license,
                })
                continue
            text = _extract_text(root)
            if len(text.encode("utf-8")) < 500:
                rejected.append({"source_id": source_id, "reason": "insufficient_extractable_article_text"})
                continue
            privacy_flags = _privacy_flags(text)
            if privacy_flags:
                # Do not persist the extracted text when conservative privacy checks fire.
                rejected.append({"source_id": source_id, "reason": "privacy_screen_quarantine", "flags": privacy_flags})
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            xml_digest = hashlib.sha256(xml_bytes).hexdigest()
            sample_id = f"europe-pmc-{pmcid.lower()}"
            text_path = candidates / f"{sample_id}.txt"
            text_path.write_text(text, encoding="utf-8")
            record = {
                "schema_version": 1,
                "sample_id": sample_id,
                "source_id": source_id,
                "pmcid": pmcid,
                "title": row.get("title"),
                "authors": row.get("authors", []),
                "doi": row.get("doi"),
                "publication_year": row.get("publication_year"),
                "source_url": f"https://europepmc.org/article/PMC/{pmcid}",
                "provider": "Europe PMC",
                "license": metadata_license,
                "license_url": SUPPORTED_LICENSES[metadata_license],
                "article_xml_license_matches_metadata": True,
                "content_sha256": digest,
                "source_xml_sha256": xml_digest,
                "byte_count": len(text.encode("utf-8")),
                "relative_path": str(text_path.relative_to(output)),
                "retrieved_at": datetime.now(timezone.utc).isoformat(),
                "privacy_status": "automated_screen_pass_requires_external_review",
                "rights_status": "pending_exact_sample_permission_review",
                "training_status": "not_assessed_not_approved",
                "training_approved": False,
                "attribution": {
                    "title": row.get("title"),
                    "authors": row.get("authors", []),
                    "source": f"Europe PMC / {pmcid}",
                    "license": metadata_license,
                    "license_url": SUPPORTED_LICENSES[metadata_license],
                    "doi": row.get("doi"),
                },
            }
            staged.append(record)
        except Exception as exc:
            errors.append({"source_id": str(source_id or ""), "error": str(exc)[:300]})
        if pause_seconds:
            time.sleep(pause_seconds)

    (output / "fulltext-candidates.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in staged), encoding="utf-8"
    )
    report = {
        "schema_version": 1,
        "pipeline": "AURORA_EUROPE_PMC_FULLTEXT_CANDIDATE_INTAKE_V1",
        "metadata_records_seen": len(rows),
        "fulltext_requests": fetched,
        "candidates_staged": len(staged),
        "rejected_or_quarantined": len(rejected),
        "errors": errors,
        "rejections": rejected,
        "supported_licences": sorted(SUPPORTED_LICENSES),
        "policy": {
            "exact_metadata_and_article_xml_license_match_required": True,
            "unsupported_or_missing_licences_rejected": True,
            "obvious_contact_and_patient_identifier_patterns_quarantined": True,
            "supplementary_files_and_figures_not_downloaded": True,
            "source_xml_not_retained": True,
            "training_rights_receipt_required": True,
            "training_approved": False,
            "training_started": False,
            "weights_changed": False,
        },
        "note": (
            "Staged text is a candidate for further rights, privacy, safety and quality review only. "
            "An allowlisted article licence and automated privacy screen do not independently establish "
            "training permission or absence of personal data. No training receipt is generated."
        ),
    }
    (output / "fulltext-intake-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
