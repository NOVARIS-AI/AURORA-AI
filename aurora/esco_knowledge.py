"""Bounded multilingual intake from the European Commission's ESCO API.

ESCO is a European labour-market classification, not a global occupational
standard. This adapter retrieves concept text in ESCO's published languages,
preserves URI/version/language provenance, and never approves model training.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from typing import Any

API_URL = "https://ec.europa.eu/esco/api/search"
API_DOCS = "https://ec.europa.eu/esco/api/doc/esco_api_doc.html"
DOWNLOAD_URL = "https://esco.ec.europa.eu/en/use-esco/download"
VERSION = "v1.2.0"
LANGUAGES = (
    "bg", "es", "cs", "da", "de", "et", "el", "en", "fr", "ga", "hr",
    "it", "lv", "lt", "hu", "mt", "nl", "pl", "pt", "ro", "sk",
    "sl", "fi", "sv", "is", "no", "ar", "uk",
)
RESOURCE_TYPES = ("Occupation", "Skill")
MAX_LANGUAGES = 28
MAX_PAGES = 2
MAX_PAGE_SIZE = 20
MAX_RECORDS = 2_240
MAX_RESPONSE_BYTES = 2_000_000
USER_AGENT = "AURORA-KnowledgeOcean/1.0 (https://github.com/NOVARIS-AI/AURORA-AI)"
SKIP_KEYS = {"uri", "href", "self", "links", "_links", "type", "class", "className", "created", "modified"}


def _request_page(language: str, resource_type: str, offset: int, limit: int, version: str = VERSION) -> dict[str, Any]:
    params = [
        ("full", "true"),
        ("language", language),
        ("type", resource_type),
        ("offset", str(offset)),
        ("limit", str(limit)),
        ("selectedVersion", version),
        ("viewObsolete", "false"),
    ]
    request = Request(
        API_URL + "?" + urlencode(params),
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    with urlopen(request, timeout=40) as response:
        raw = response.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("ESCO API response exceeded the configured byte cap")
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("ESCO API returned a non-object response")
    return payload


def _resource_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen_objects: set[int] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            marker = id(value)
            if marker in seen_objects:
                return
            seen_objects.add(marker)
            uri = value.get("uri") or value.get("URI")
            if isinstance(uri, str) and uri.startswith(("http://data.europa.eu/esco/", "https://data.europa.eu/esco/")):
                found.append(value)
                return
            for key, child in value.items():
                if key not in {"_links", "links"}:
                    walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(payload)
    unique: dict[str, dict[str, Any]] = {}
    for row in found:
        uri = str(row.get("uri") or row.get("URI"))
        unique.setdefault(uri, row)
    return list(unique.values())


def _flatten_text(value: Any, prefix: str = "") -> list[str]:
    parts: list[str] = []
    if isinstance(value, str):
        text = value.strip()
        if text and not text.startswith(("http://", "https://")) and len(text) > 1:
            parts.append(f"{prefix}: {text}" if prefix else text)
    elif isinstance(value, dict):
        for key, child in value.items():
            if key in SKIP_KEYS or key.startswith("_"):
                continue
            parts.extend(_flatten_text(child, f"{prefix} {key}".strip()))
    elif isinstance(value, list):
        for child in value:
            parts.extend(_flatten_text(child, prefix))
    return parts


def _preferred_label(row: dict[str, Any]) -> str:
    for key in ("preferredLabel", "title", "label"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            for candidate in value.values():
                if isinstance(candidate, str) and candidate.strip():
                    return candidate.strip()
    return ""


def _concept_record(row: dict[str, Any], language: str, resource_type: str) -> dict[str, Any] | None:
    uri = str(row.get("uri") or row.get("URI") or "").strip()
    label = _preferred_label(row)
    text_fields: list[str] = []
    for key in (
        "preferredLabel", "altLabels", "hiddenLabels", "description", "scopeNote",
        "definition", "code", "skillType", "reuseLevel", "isEssentialFor",
        "isOptionalFor", "broader", "related", "regulatedProfessionNote",
    ):
        if key in row:
            text_fields.extend(_flatten_text(row[key], key))
    if label and not any(label in part for part in text_fields):
        text_fields.insert(0, f"Preferred label: {label}")
    text_fields = list(dict.fromkeys(text_fields))
    content = "\n".join(text_fields).strip()
    if not uri.startswith(("http://data.europa.eu/esco/", "https://data.europa.eu/esco/")) or not content:
        return None
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return {
        "schema_version": 1,
        "provider": "esco_web_service_api",
        "source": "European Skills, Competences, Qualifications and Occupations (ESCO)",
        "source_id": f"esco:{VERSION}:{language}:{uri}",
        "concept_uri": uri,
        "title": label or uri.rsplit("/", 1)[-1],
        "concept_type": resource_type,
        "language": language,
        "source_url": uri,
        "api_docs_url": API_DOCS,
        "dataset_version": VERSION,
        "content": content,
        "content_sha256": digest,
        "license": "European Commission reuse terms for ESCO classification",
        "license_url": "https://esco.ec.europa.eu/en/about-esco/faq",
        "attribution": "This service uses the ESCO classification of the European Commission.",
        "adaptation_notice": "Any modified or adapted version of ESCO must be clearly indicated as such.",
        "geographic_scope": "European labour-market classification",
        "subject_domains": ["vocational_education", "occupational_skills", "career_information", "qualifications"],
        "privacy_status": "automated_pattern_screen_pending",
        "rights_status": "european_commission_reuse_conditions_acknowledgement_and_adaptation_notice_required",
        "truth_status": "institutional_classification_not_independent_fact_verification",
        "quality_status": "source_curated_but_item_level_assessment_pending",
        "safety_status": "unassessed",
        "content_format": "multilingual_structured_concept_text",
        "metadata_only": False,
        "full_text_fetched": True,
        "training_status": "not_assessed_not_approved",
        "training_approved": False,
    }


def collect_esco(
    output_dir: str | Path,
    *,
    languages: tuple[str, ...] | list[str] = LANGUAGES,
    resource_types: tuple[str, ...] | list[str] = RESOURCE_TYPES,
    pages_per_type_language: int = 1,
    page_size: int = 20,
    pause_seconds: float = 0.25,
    version: str = VERSION,
) -> dict[str, Any]:
    langs = tuple(dict.fromkeys(languages))
    types = tuple(dict.fromkeys(resource_types))
    if not langs or len(langs) > MAX_LANGUAGES or any(lang not in LANGUAGES for lang in langs):
        raise ValueError("languages must be a nonempty subset of the 27 documented ESCO language codes")
    if not types or any(kind not in RESOURCE_TYPES for kind in types):
        raise ValueError("resource_types must contain Occupation and/or Skill")
    if not isinstance(pages_per_type_language, int) or not 1 <= pages_per_type_language <= MAX_PAGES:
        raise ValueError(f"pages_per_type_language must be between 1 and {MAX_PAGES}")
    if not isinstance(page_size, int) or not 1 <= page_size <= MAX_PAGE_SIZE:
        raise ValueError(f"page_size must be between 1 and {MAX_PAGE_SIZE}")
    if not isinstance(version, str) or not version.startswith("v1."):
        raise ValueError("version must be an explicit ESCO v1.x dataset version")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    requests = 0
    errors: list[dict[str, str]] = []
    page_reports: list[dict[str, Any]] = []

    for language in langs:
        for resource_type in types:
            for page in range(pages_per_type_language):
                offset = page * page_size
                try:
                    payload = _request_page(language, resource_type, offset, page_size, version)
                    rows = _resource_rows(payload)
                    accepted = 0
                    for item in rows:
                        record = _concept_record(item, language, resource_type)
                        if not record or record["source_id"] in seen:
                            continue
                        seen.add(record["source_id"])
                        records.append(record)
                        accepted += 1
                        if len(records) >= MAX_RECORDS:
                            break
                    page_reports.append({
                        "language": language, "resource_type": resource_type,
                        "offset": offset, "returned": len(rows), "accepted": accepted,
                        "status": "fetched",
                    })
                except Exception as exc:
                    errors.append({
                        "language": language, "resource_type": resource_type,
                        "offset": str(offset), "error": str(exc)[:240],
                    })
                    page_reports.append({
                        "language": language, "resource_type": resource_type,
                        "offset": offset, "returned": 0, "accepted": 0,
                        "status": "unavailable_or_rejected",
                    })
                requests += 1
                if len(records) >= MAX_RECORDS:
                    break
                time.sleep(max(0.0, min(pause_seconds, 5.0)))
            if len(records) >= MAX_RECORDS:
                break
        if len(records) >= MAX_RECORDS:
            break

    data_path = output / "esco-knowledge.jsonl"
    data_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records),
        encoding="utf-8",
    )
    report = {
        "provider": "esco_web_service_api",
        "dataset_version": version,
        "languages_requested": list(langs),
        "resource_types_requested": list(types),
        "api_requests": requests,
        "records": len(records),
        "languages_with_records": sorted({row["language"] for row in records}),
        "page_reports": page_reports,
        "errors": errors,
        "full_text_fetched": bool(records),
        "geographic_scope": "European labour-market classification",
        "global_scope_note": "ESCO is one regional classification; connect it with national, regional, indigenous, community, informal, apprenticeship, and non-certified knowledge sources.",
        "reuse_conditions": [
            "Acknowledge ESCO using the European Commission's required statement.",
            "Clearly indicate any modified or adapted ESCO content.",
            "Preserve source URIs, language, dataset version, and attribution.",
        ],
        "training_approved": False,
        "training_started": False,
        "limitations": [
            "ESCO is not a global occupational standard and does not represent every country's labour market.",
            "Concept descriptions and skill labels are not practical training manuals or proof of competence.",
            "Reuse acknowledgement and adaptation conditions, privacy screening, evidence review, and model-training eligibility remain separate checks.",
        ],
    }
    (output / "esco-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
