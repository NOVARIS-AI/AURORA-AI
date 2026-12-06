"""Bounded Wikidata intake for AURORA's text-only Knowledge Ocean lane.

Wikidata statements are preserved as community-maintained claims, not treated as
automatically true. Structured data is CC0; media and linked works can have
separate terms and are not downloaded here.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

API_URL = "https://www.wikidata.org/w/api.php"
USER_AGENT = (
    "AURORA-KnowledgeOcean/0.1 "
    "(https://github.com/NOVARIS-AI/AURORA-AI; contact: schoolershubit5@gmail.com)"
)
MAX_ENTITIES_HARD_LIMIT = 1000
MAX_STATEMENTS_PER_ENTITY = 60


class WikidataIntakeError(ValueError):
    """Raised when bounded Wikidata intake cannot complete safely."""


def _api_request(params: dict[str, Any], *, timeout: float = 20.0) -> dict[str, Any]:
    query = dict(params)
    query.update({"format": "json", "formatversion": 2, "maxlag": 10})
    url = API_URL + "?" + urllib.parse.urlencode(query)
    request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
    )
    # Wikimedia can report substantial replica lag. Respect the reported lag
    # and retry longer instead of failing the entire Knowledge Ocean run.
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                final = urllib.parse.urlparse(response.geturl())
                if final.scheme != "https" or final.hostname != "www.wikidata.org":
                    raise WikidataIntakeError("Wikidata API redirected outside www.wikidata.org.")
                raw = response.read(8_000_001)
                if len(raw) > 8_000_000:
                    raise WikidataIntakeError("Wikidata response exceeded the 8 MB safety limit.")
        except (OSError, urllib.error.URLError) as exc:
            if attempt == 4:
                raise WikidataIntakeError(f"Wikidata API request failed: {exc}") from exc
            time.sleep(min(2 ** attempt, 16))
            continue
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WikidataIntakeError(f"Wikidata returned invalid JSON: {exc}") from exc
        if isinstance(data, dict) and isinstance(data.get("error"), dict):
            error = data["error"]
            if error.get("code") == "maxlag" and attempt < 4:
                try:
                    lag = float(error.get("lag", 2))
                except (TypeError, ValueError):
                    lag = 2.0
                time.sleep(min(max(lag + 2.0, 2.0), 60.0))
                continue
            raise WikidataIntakeError(f"Wikidata API error: {error}")
        if not isinstance(data, dict):
            raise WikidataIntakeError("Wikidata returned an unexpected payload.")
        return data
    raise WikidataIntakeError("Wikidata API retries exhausted.")


def _search_entities(term: str, limit: int) -> list[str]:
    data = _api_request({
        "action": "wbsearchentities",
        "search": term,
        "language": "en",
        "uselang": "en",
        "type": "item",
        "limit": limit,
    })
    rows = data.get("search", [])
    return [
        row["id"] for row in rows
        if isinstance(row, dict) and isinstance(row.get("id"), str)
        and row["id"].startswith("Q")
    ]


def _enrich_statement_labels(records: list[dict[str, Any]]) -> list[str]:
    """Resolve labels in bounded shared batches, rather than one request per entity."""
    identifiers: set[str] = set()
    for record in records:
        for statement in record.get("statements", []):
            if not isinstance(statement, dict):
                continue
            prop = statement.get("property")
            if isinstance(prop, str) and prop.startswith("P"):
                identifiers.add(prop)
            datavalue = statement.get("mainsnak", {}).get("datavalue", {})
            value = datavalue.get("value") if isinstance(datavalue, dict) else None
            if isinstance(value, dict) and isinstance(value.get("id"), str) and value["id"].startswith("Q"):
                identifiers.add(value["id"])
    valid = sorted(identifiers)[:500]
    labels: dict[str, str] = {}
    errors: list[str] = []
    for offset in range(0, len(valid), 50):
        batch = valid[offset:offset + 50]
        try:
            data = _api_request({
                "action": "wbgetentities",
                "ids": "|".join(batch),
                "languages": "en",
                "props": "labels",
            })
        except WikidataIntakeError as exc:
            errors.append(str(exc)[:500])
            # Keep original Q/P identifiers and all source statements.
            # Stop requesting labels while the service is lagging.
            break
        entities = data.get("entities", {})
        if isinstance(entities, dict):
            for identifier, entity in entities.items():
                label = entity.get("labels", {}).get("en", {}).get("value") if isinstance(entity, dict) else None
                if isinstance(label, str) and label.strip():
                    labels[identifier] = label.strip()[:300]
        if offset + 50 < len(valid):
            time.sleep(0.25)
    for record in records:
        for statement in record.get("statements", []):
            prop = statement.get("property")
            if isinstance(prop, str) and prop in labels:
                statement["property_label"] = labels[prop]
            datavalue = statement.get("mainsnak", {}).get("datavalue", {})
            value = datavalue.get("value") if isinstance(datavalue, dict) else None
            if isinstance(value, dict) and isinstance(value.get("id"), str) and value["id"] in labels:
                statement["value_entity_label"] = labels[value["id"]]
    # Re-render after labels are enriched so the candidate text uses readable
    # property/entity names rather than only Wikidata identifiers.
    for record in records:
        lines = []
        if record.get("label"):
            lines.append(f"Entity: {record['label']}")
        if record.get("description"):
            lines.append(f"Description: {record['description']}")
        if record.get("aliases"):
            lines.append("Aliases: " + "; ".join(record["aliases"]))
        for statement in record.get("statements", []):
            prop = statement.get("property_label") or statement.get("property") or "Property"
            mainsnak = statement.get("mainsnak", {})
            datavalue = mainsnak.get("datavalue", {}) if isinstance(mainsnak, dict) else {}
            value = datavalue.get("value") if isinstance(datavalue, dict) else None
            if isinstance(value, dict):
                rendered = statement.get("value_entity_label") or value.get("text") or value.get("amount") or value.get("time") or value.get("id") or json.dumps(value, ensure_ascii=False, sort_keys=True)
            elif value is not None:
                rendered = str(value)
            else:
                rendered = "value not supplied"
            lines.append(f"{prop}: {rendered}")
        if record.get("reference_urls"):
            lines.append("Reference URLs: " + "; ".join(record["reference_urls"]))
        record["content"] = "\n".join(lines)
    return errors



def _entity_record(entity_id: str, entity_payload: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Build one preserved record, accepting an entity from a shared API batch."""
    if entity_payload is None:
        data = _api_request({
            "action": "wbgetentities",
            "ids": entity_id,
            "languages": "en",
            "props": "labels|descriptions|aliases|claims|sitelinks",
        })
        entities = data.get("entities", {})
        entity = entities.get(entity_id) if isinstance(entities, dict) else None
    else:
        entity = entity_payload
    if not isinstance(entity, dict) or entity.get("missing") is not None:
        return None

    labels = entity.get("labels", {})
    descriptions = entity.get("descriptions", {})
    aliases = entity.get("aliases", {})
    claims = entity.get("claims", {})
    label = labels.get("en", {}).get("value") if isinstance(labels, dict) else None
    description = descriptions.get("en", {}).get("value") if isinstance(descriptions, dict) else None
    alias_rows = aliases.get("en", []) if isinstance(aliases, dict) else []
    alias_values = [row.get("value") for row in alias_rows[:30] if isinstance(row, dict) and isinstance(row.get("value"), str)]

    statement_rows = []
    reference_urls = set()
    statement_count = 0
    if isinstance(claims, dict):
        for property_id, statements in sorted(claims.items()):
            if not isinstance(statements, list):
                continue
            for statement in statements:
                if not isinstance(statement, dict):
                    continue
                statement_count += 1
                if len(statement_rows) < MAX_STATEMENTS_PER_ENTITY:
                    statement_rows.append({
                        "property": property_id,
                        "rank": statement.get("rank"),
                        "mainsnak": statement.get("mainsnak"),
                        "qualifiers": statement.get("qualifiers", {}),
                        "references": statement.get("references", []),
                    })
                for reference in statement.get("references", []):
                    snaks = reference.get("snaks", {}) if isinstance(reference, dict) else {}
                    if not isinstance(snaks, dict):
                        continue
                    for snak_rows in snaks.values():
                        if not isinstance(snak_rows, list):
                            continue
                        for snak in snak_rows:
                            value = snak.get("datavalue", {}).get("value") if isinstance(snak, dict) else None
                            if isinstance(value, str) and value.startswith("https://"):
                                reference_urls.add(value)

    sitelinks = entity.get("sitelinks", {})
    enwiki = sitelinks.get("enwiki", {}) if isinstance(sitelinks, dict) else {}
    canonical = f"https://www.wikidata.org/wiki/{entity_id}"
    # Render the structured record into a searchable text view while preserving
    # the original statements and reference URLs in the same source record.
    text_lines = []
    if isinstance(label, str) and label.strip():
        text_lines.append(f"Entity: {label.strip()}")
    if isinstance(description, str) and description.strip():
        text_lines.append(f"Description: {description.strip()}")
    if alias_values:
        text_lines.append("Aliases: " + "; ".join(alias_values))
    for statement in statement_rows:
        property_name = statement.get("property_label") or statement.get("property") or "Property"
        mainsnak = statement.get("mainsnak", {})
        datavalue = mainsnak.get("datavalue", {}) if isinstance(mainsnak, dict) else {}
        value = datavalue.get("value") if isinstance(datavalue, dict) else None
        if isinstance(value, dict):
            rendered = statement.get("value_entity_label") or value.get("text") or value.get("amount") or value.get("time") or value.get("id") or json.dumps(value, ensure_ascii=False, sort_keys=True)
        elif value is not None:
            rendered = str(value)
        else:
            rendered = "value not supplied"
        text_lines.append(f"{property_name}: {rendered}")
    if reference_urls:
        text_lines.append("Reference URLs: " + "; ".join(sorted(reference_urls)))
    readable_content = "\n".join(text_lines)
    canonical_json = json.dumps(entity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "schema_version": 1,
        "source": "Wikidata",
        "source_id": f"wikidata:{entity_id}",
        "entity_id": entity_id,
        "entity_url": canonical,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "label": label,
        "description": description,
        "content": readable_content,
        "aliases": alias_values,
        "english_wikipedia_title": enwiki.get("title") if isinstance(enwiki, dict) else None,
        "statement_count": statement_count,
        "statements": statement_rows,
        "reference_urls": sorted(reference_urls),
        "record_sha256": hashlib.sha256(canonical_json.encode("utf-8")).hexdigest(),
        "license": "CC0-1.0 for Wikidata structured data",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "knowledge_status": "source_attributed_pending_independent_claim_verification",
        "evidence_status": "references_present_not_independently_verified" if reference_urls else "no_reference_urls_detected",
        "training_status": "not_assessed_not_approved",
        "raw_structured_record_preserved": True,
    }


def collect_wikidata_knowledge(
    *,
    output_dir: str | Path,
    topics: list[str],
    max_entities: int = 30,
    results_per_topic: int = 3,
    pause_seconds: float = 0.5,
) -> dict[str, Any]:
    if not 1 <= max_entities <= MAX_ENTITIES_HARD_LIMIT:
        raise WikidataIntakeError(f"max_entities must be between 1 and {MAX_ENTITIES_HARD_LIMIT}.")
    if not 1 <= results_per_topic <= 10:
        raise WikidataIntakeError("results_per_topic must be between 1 and 10.")
    if not 0.25 <= pause_seconds <= 10:
        raise WikidataIntakeError("pause_seconds must be between 0.25 and 10.")
    if not topics or any(not isinstance(term, str) or not term.strip() for term in topics):
        raise WikidataIntakeError("At least one non-empty topic is required.")

    ids: list[str] = []
    seen: set[str] = set()
    search_errors = []
    entity_errors = []
    for topic in topics:
        try:
            for entity_id in _search_entities(topic.strip(), results_per_topic):
                if entity_id not in seen:
                    seen.add(entity_id)
                    ids.append(entity_id)
                    if len(ids) >= max_entities:
                        break
        except WikidataIntakeError as exc:
            search_errors.append({"topic": topic, "error": str(exc)})
        if len(ids) >= max_entities:
            break
        time.sleep(pause_seconds)
    if not ids:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        output = out / "wikidata-knowledge.jsonl"
        output.write_text("", encoding="utf-8")
        report = {
            "schema_version": 1, "pipeline": "wikidata_text_knowledge_intake",
            "retrieved_at": datetime.now(timezone.utc).isoformat(), "topics": topics,
            "entities_requested": 0, "entities_stored": 0, "entities_with_reference_urls": 0,
            "search_errors": search_errors, "entity_errors": [],
            "output_file": output.name, "modality": "text", "source": "Wikidata",
            "collection_status": "temporarily_unavailable_or_no_matches",
            "training_approved": False, "training_started": False,
            "automatic_fact_verification": False
        }
        (out / "wikidata-intake-report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return report

    records = []
    # Fetch entity payloads in bounded batches. A per-entity request would
    # require hundreds of sequential API calls at the expanded corpus size.
    # Wikidata's wbgetentities endpoint supports multiple IDs per request.
    batch_size = 50
    for offset in range(0, len(ids), batch_size):
        batch = ids[offset:offset + batch_size]
        try:
            data = _api_request({
                "action": "wbgetentities",
                "ids": "|".join(batch),
                "languages": "en",
                "props": "labels|descriptions|aliases|claims|sitelinks",
            })
            entities = data.get("entities", {})
            if not isinstance(entities, dict):
                raise WikidataIntakeError("Wikidata batch response omitted its entities map.")
            for entity_id in batch:
                entity_payload = entities.get(entity_id)
                if not isinstance(entity_payload, dict):
                    entity_errors.append({"entity_id": entity_id, "error": "Entity missing from batch response."})
                    continue
                record = _entity_record(entity_id, entity_payload=entity_payload)
                if record:
                    records.append(record)
        except WikidataIntakeError as exc:
            for entity_id in batch:
                entity_errors.append({"entity_id": entity_id, "error": str(exc)})
        if offset + batch_size < len(ids):
            time.sleep(pause_seconds)

    label_enrichment_errors = _enrich_statement_labels(records)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    output = out / "wikidata-knowledge.jsonl"
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    report = {
        "schema_version": 1,
        "pipeline": "wikidata_text_knowledge_intake",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "topics": topics,
        "entities_requested": len(ids),
        "entities_stored": len(records),
        "entities_with_reference_urls": sum(bool(row["reference_urls"]) for row in records),
        "search_errors": search_errors,
        "entity_errors": entity_errors,
        "label_enrichment_errors": label_enrichment_errors,
        "output_file": output.name,
        "modality": "text",
        "source": "Wikidata",
        "training_approved": False,
        "training_started": False,
        "automatic_fact_verification": False,
        "policy": {
            "structured_data_license": "CC0-1.0",
            "preserve_statements_and_reference_urls": True,
            "references_are_not_automatic_proof": True,
            "community_statements_require_claim_assessment": True,
            "media_and_linked_works_not_downloaded": True,
        },
    }
    (out / "wikidata-intake-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
