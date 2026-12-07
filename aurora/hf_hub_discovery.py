"""Read-only, revision-pinned Hugging Face Hub model discovery for AURORA.

This module retrieves public repository metadata only. It never downloads model
files, runs inference, accepts private tokens, or grants training approval.
Returned license metadata is a claim to review, not a permission.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen

API_ROOT = "https://huggingface.co/api/models"
_SHA_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
_ALLOWED_QUERY_KEYS = {"lane", "query", "limit"}


class HubDiscoveryError(ValueError):
    """Raised for invalid discovery configuration or Hub responses."""


def load_discovery_config(path: str | Path) -> dict[str, Any]:
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HubDiscoveryError(f"Cannot read discovery config: {exc}") from exc
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise HubDiscoveryError("Unsupported Hub discovery config.")
    queries = config.get("queries")
    if not isinstance(queries, list) or not queries:
        raise HubDiscoveryError("Discovery config must contain queries.")
    seen: set[str] = set()
    for item in queries:
        if not isinstance(item, dict) or set(item) - _ALLOWED_QUERY_KEYS:
            raise HubDiscoveryError("Each query must contain only lane, query and limit.")
        lane, query, limit = item.get("lane"), item.get("query"), item.get("limit")
        if not isinstance(lane, str) or not lane or lane in seen:
            raise HubDiscoveryError("Query lanes must be non-empty and unique.")
        if not isinstance(query, str) or not query.strip() or len(query) > 100:
            raise HubDiscoveryError(f"Invalid search query for lane {lane}.")
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 20:
            raise HubDiscoveryError("Each query limit must be between 1 and 20.")
        seen.add(lane)
    if config.get("max_requests_per_minute") != 10:
        raise HubDiscoveryError("Discovery rate limit must remain at or below 10 requests/minute.")
    if config.get("download_model_files") is not False or config.get("training_authorized") is not False:
        raise HubDiscoveryError("Discovery must not download weights or authorize training.")
    return config


def _default_get_json(url: str, timeout: float = 20.0) -> tuple[Any, str | None]:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.netloc != "huggingface.co" or not parsed.path.startswith("/api/models"):
        raise HubDiscoveryError("Refusing a non-Hugging-Face or non-model-API URL.")
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "AURORA-Hub-Research/1.0"})
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
            return payload, response.headers.get("Link")
    except (HTTPError, URLError, TimeoutError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HubDiscoveryError(f"Hugging Face metadata request failed: {exc}") from exc


def _architecture_summary(config: Any) -> dict[str, Any]:
    """Keep only architecture fields useful for comparison; never retain arbitrary config."""
    if not isinstance(config, dict):
        return {}
    allowed = (
        "model_type", "architectures", "hidden_size", "d_model", "num_hidden_layers",
        "n_layer", "num_layers", "num_attention_heads", "n_head",
        "num_key_value_heads", "num_kv_heads", "vocab_size",
        "max_position_embeddings", "max_sequence_length", "is_encoder_decoder",
        "torch_dtype", "vision_config", "audio_config", "text_config",
    )
    summary: dict[str, Any] = {}
    for key in allowed:
        value = config.get(key)
        if key in {"vision_config", "audio_config", "text_config"} and isinstance(value, dict):
            summary[key] = {
                child: value[child] for child in (
                    "model_type", "hidden_size", "num_hidden_layers",
                    "num_attention_heads", "num_key_value_heads",
                    "image_size", "patch_size", "num_mel_bins",
                ) if child in value and isinstance(value[child], (str, int, float, bool))
            }
        elif isinstance(value, (str, int, float, bool)) or (
            key == "architectures" and isinstance(value, list)
            and all(isinstance(entry, str) for entry in value[:20])
        ):
            summary[key] = value
    return summary


def _normalise_model(item: dict[str, Any], lane: str, query: str) -> dict[str, Any] | None:
    repo_id, sha = item.get("id"), item.get("sha")
    if not isinstance(repo_id, str) or not repo_id or not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
        return None
    tags = item.get("tags") if isinstance(item.get("tags"), list) else []
    card_data = item.get("cardData") if isinstance(item.get("cardData"), dict) else {}
    return {
        "lane": lane,
        "search_query": query,
        "repo_id": repo_id,
        "revision": sha.lower(),
        "repository_url": f"https://huggingface.co/{repo_id}",
        "last_modified": item.get("lastModified"),
        "pipeline_tag": item.get("pipeline_tag"),
        "library_name": item.get("library_name"),
        "tags": sorted({tag for tag in tags if isinstance(tag, str)}),
        "license_claim": card_data.get("license") or item.get("license"),
        "license_review_status": "unverified_claim_only",
        "gated": item.get("gated"),
        "private": item.get("private"),
        "downloads_30d": item.get("downloads"),
        "likes": item.get("likes"),
        "architecture_metadata": _architecture_summary(item.get("config")),
        "architecture_metadata_status": "available" if isinstance(item.get("config"), dict) else "not_returned_by_hub",
        "candidate_status": "research_candidate_pending_review",
        "checkpoint_downloaded": False,
        "training_eligible": False,
    }


def discover_models(
    config_path: str | Path,
    *,
    get_json: Callable[[str], tuple[Any, str | None]] = _default_get_json,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    config = load_discovery_config(config_path)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    requests_made = 0
    for query_spec in config["queries"]:
        if requests_made:
            sleep(6.0)  # conservative global pacing: <=10 requests/minute
        params = urlencode([
            ("search", query_spec["query"]),
            ("limit", query_spec["limit"]),
            ("sort", "downloads"),
            ("direction", -1),
            ("expand[]", "config"),
            ("expand[]", "cardData"),
            ("expand[]", "lastModified"),
            ("expand[]", "downloads"),
            ("expand[]", "likes"),
            ("expand[]", "pipeline_tag"),
            ("expand[]", "library_name"),
            ("expand[]", "tags"),
        ])
        url = f"{API_ROOT}?{params}"
        try:
            payload, _link = get_json(url)
            requests_made += 1
            if not isinstance(payload, list):
                raise HubDiscoveryError("Hub model search response was not a list.")
            for raw in payload:
                if not isinstance(raw, dict):
                    continue
                candidate = _normalise_model(raw, query_spec["lane"], query_spec["query"])
                if candidate is None:
                    continue
                key = (candidate["repo_id"], candidate["revision"])
                if key not in seen:
                    seen.add(key)
                    results.append(candidate)
        except HubDiscoveryError as exc:
            errors.append({"lane": query_spec["lane"], "error": str(exc)})
    return {
        "schema_version": 1,
        "provider": "huggingface_hub",
        "discovery_mode": "read_only_public_metadata",
        "query_count": len(config["queries"]),
        "requests_made": requests_made,
        "candidate_count": len(results),
        "candidates": results,
        "errors": errors,
        "execution_and_approval": {
            "model_files_downloaded": False,
            "inference_executed": False,
            "remote_jobs_launched": False,
            "weights_changed": False,
            "training_authorized": False,
            "training_eligible_candidates": 0,
            "license_claims_verified": False,
        },
    }


def write_discovery_report(report: dict[str, Any], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
