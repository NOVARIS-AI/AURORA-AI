"""Bounded full-text intake from the official O*NET 31.0 database.

O*NET describes US occupations; it is a regional workforce reference, not a
global taxonomy. Only the downloadable database files are in scope. Attribution,
privacy, embedded exceptions, and training eligibility remain separate checks.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

BASE = "https://www.onetcenter.org/dl_files/database/db_31_0_json"
LICENSE_URL = "https://www.onetcenter.org/license_db.html"
DATABASE_URL = "https://www.onetcenter.org/database.html"
USER_AGENT = "AURORA-KnowledgeOcean/1.0 (https://github.com/NOVARIS-AI/AURORA-AI)"
TABLES = ("occupation_data", "task_statements", "essential_skills", "knowledge", "work_activities")
MAX_TABLE_BYTES = 15_000_000
MAX_TOTAL_BYTES = 45_000_000
MAX_RECORDS = 5_000


def _download_table(name: str) -> tuple[dict[str, Any], int]:
    url = f"{BASE}/{name}.json"
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(request, timeout=45) as response:
        raw = response.read(MAX_TABLE_BYTES + 1)
    if len(raw) > MAX_TABLE_BYTES:
        raise ValueError(f"{name} exceeded per-table byte cap")
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("row"), list):
        raise ValueError(f"{name} did not match expected O*NET JSON table schema")
    return payload, len(raw)


def _text_fields(row: dict[str, Any]) -> list[str]:
    values: list[str] = []
    excluded = ("code", "id", "date", "source", "scale", "standard_error", "confidence", "lower_ci", "upper_ci", "data_value", "n")
    for key, value in row.items():
        if not isinstance(value, str) or not value.strip():
            continue
        if any(token in key.lower() for token in excluded):
            continue
        if len(value.strip()) < 3:
            continue
        values.append(f"{key.replace('_', ' ').title()}: {value.strip()}")
    return values


def collect_onet(output_dir: str | Path, *, pause_seconds: float = 0.25) -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables: dict[str, list[dict[str, Any]]] = {}
    table_reports: list[dict[str, Any]] = []
    total_bytes = 0
    errors: list[dict[str, str]] = []

    for name in TABLES:
        try:
            payload, byte_count = _download_table(name)
            if total_bytes + byte_count > MAX_TOTAL_BYTES:
                errors.append({"table": name, "error": "run_total_byte_cap_reached"})
                continue
            rows = [row for row in payload["row"] if isinstance(row, dict)]
            tables[name] = rows
            total_bytes += byte_count
            table_reports.append({"table": name, "rows": len(rows), "bytes": byte_count, "status": "fetched"})
        except Exception as exc:
            errors.append({"table": name, "error": str(exc)[:240]})
            table_reports.append({"table": name, "rows": 0, "bytes": 0, "status": "unavailable_or_rejected"})
        time.sleep(max(0.0, min(pause_seconds, 5.0)))

    occupations: dict[str, dict[str, Any]] = {}
    for row in tables.get("occupation_data", []):
        code = str(row.get("onetsoc_code") or "").strip()
        if code:
            occupations[code] = {
                "code": code,
                "title": str(row.get("title") or "Occupation").strip(),
                "description": str(row.get("description") or "").strip(),
                "sections": [],
            }

    for table_name in TABLES[1:]:
        for row in tables.get(table_name, []):
            code = str(row.get("onetsoc_code") or "").strip()
            if code not in occupations:
                continue
            fields = _text_fields(row)
            if fields:
                occupations[code]["sections"].append((table_name, fields))

    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for code, item in sorted(occupations.items()):
        parts = [f"Occupation: {item['title']}", f"O*NET-SOC code: {code}"]
        if item["description"]:
            parts.append(f"Description: {item['description']}")
        for table_name, fields in item["sections"]:
            parts.append(table_name.replace("_", " ").title() + ": " + "; ".join(fields))
        content = "\n".join(parts).strip()
        if len(content.encode("utf-8")) < 200:
            continue
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        records.append({
            "schema_version": 1,
            "provider": "onet_database_31_0",
            "source": "O*NET 31.0 Database",
            "source_id": f"onet:31.0:{code}",
            "title": item["title"],
            "source_url": DATABASE_URL,
            "content": content,
            "content_sha256": digest,
            "license": "CC-BY-4.0",
            "license_url": LICENSE_URL,
            "attribution": "O*NET 31.0 Database, U.S. Department of Labor, Employment and Training Administration (USDOL/ETA). Used under CC BY 4.0. O*NET® is a trademark of USDOL/ETA.",
            "license_version": "O*NET 31.0",
            "geographic_scope": "United States",
            "subject_domains": ["vocational_education", "occupational_skills", "workforce_knowledge", "career_information"],
            "privacy_status": "automated_pattern_screen_pending",
            "rights_status": "database_cc_by_4_identified_item_exceptions_and_embedded_content_scope_require_review",
            "truth_status": "unverified",
            "quality_status": "unknown",
            "safety_status": "unknown",
            "content_format": "occupation_profile_compiled_from_official_json_tables",
            "metadata_only": False,
            "full_text_fetched": True,
            "training_status": "not_assessed_not_approved",
            "training_approved": False,
        })
        if len(records) >= MAX_RECORDS:
            break

    data_path = out / "onet-knowledge.jsonl"
    data_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records), encoding="utf-8")
    report = {
        "provider": "onet_database_31_0",
        "database_version": "31.0",
        "tables": table_reports,
        "records": len(records),
        "downloaded_bytes": total_bytes,
        "errors": errors,
        "full_text_fetched": bool(records),
        "geographic_scope": "United States",
        "global_scope_note": "One regional occupational reference; must be cross-linked with other national, regional, community, informal, and non-certified knowledge sources.",
        "training_approved": False,
        "training_started": False,
        "limitations": [
            "O*NET describes occupations in the US economy and is not a global occupational standard.",
            "The CC BY 4.0 notice applies to downloadable database files; review stated exceptions and any embedded third-party material.",
            "Attribution and trademark conditions must be retained; privacy, evidence, quality, safety, and training scope remain separate reviews.",
            "This is an occupation-profile compilation, not practical step-by-step trade instruction or proof of individual competence.",
        ],
    }
    (out / "onet-report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
