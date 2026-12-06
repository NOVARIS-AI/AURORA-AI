"""Modality-scoped Knowledge Ocean source registry."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class KnowledgeOceanRegistryError(ValueError):
    pass


def load_registry(path: str | Path) -> dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise KnowledgeOceanRegistryError(f"Cannot load Knowledge Ocean registry: {exc}") from exc
    if not isinstance(data, dict) or data.get("operating_rule") != "one_modality_per_ingestion_run":
        raise KnowledgeOceanRegistryError("Registry must enforce one modality per ingestion run.")
    if not isinstance(data.get("modalities"), dict) or not isinstance(data.get("sources"), list):
        raise KnowledgeOceanRegistryError("Registry is missing modalities or sources.")
    return data


def sources_for_modality(registry: dict[str, Any], modality: str, *, active_only: bool = True) -> list[dict[str, Any]]:
    modalities = registry.get("modalities", {})
    if modality not in modalities:
        raise KnowledgeOceanRegistryError(f"Unknown modality: {modality}")
    if modalities[modality].get("status") not in {"active", "planned"}:
        raise KnowledgeOceanRegistryError(f"Modality is not available: {modality}")
    found = [source for source in registry.get("sources", [])
             if source.get("modality") == modality]
    if active_only:
        found = [source for source in found if source.get("status") == "active_adapter"]
    return found


def validate_source_selection(registry: dict[str, Any], modality: str, source_ids: list[str]) -> list[dict[str, Any]]:
    if not source_ids:
        raise KnowledgeOceanRegistryError("Select at least one source for the requested modality.")
    if len(source_ids) != len(set(source_ids)):
        raise KnowledgeOceanRegistryError("Duplicate source IDs are not allowed.")
    available = {source["id"]: source for source in sources_for_modality(registry, modality)}
    unknown = sorted(set(source_ids) - set(available))
    if unknown:
        raise KnowledgeOceanRegistryError(
            f"Sources are not active for modality {modality}: {', '.join(unknown)}"
        )
    return [available[source_id] for source_id in source_ids]
