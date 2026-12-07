"""Rights-gated, bounded materialization of referenced image/audio/video assets.

No network access occurs unless the caller explicitly invokes materialize_media().
The stage never changes approval fields and never makes an asset training-eligible.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import mimetypes
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

APPROVAL_FIELDS = ("rights_status", "privacy_status", "quality_status", "training_status")
MIME_BY_MODALITY = {
    "image": {"image/jpeg", "image/png", "image/webp", "image/gif"},
    "audio": {"audio/mpeg", "audio/wav", "audio/x-wav", "audio/flac", "audio/ogg", "audio/mp4", "audio/aac"},
    "video": {"video/mp4", "video/webm", "video/quicktime"},
}
DEFAULT_MAX_ASSET_BYTES = 25 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 250 * 1024 * 1024


class MediaMaterializationError(ValueError):
    """Unsafe or invalid media materialization request."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _approved(record: dict[str, Any]) -> bool:
    context = record.get("source_context") or {}
    return all(context.get(field) == "approved" for field in APPROVAL_FIELDS)


def _validated_url(url: str, allowed_hosts: set[str]) -> tuple[str, str]:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise MediaMaterializationError("Only credential-free HTTPS media URLs are accepted.")
    host = parsed.hostname.lower().rstrip(".")
    if parsed.port not in (None, 443):
        raise MediaMaterializationError("Non-standard media URL ports are blocked.")
    if host not in allowed_hosts:
        raise MediaMaterializationError(f"Host is not allowlisted: {host}")
    try:
        addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise MediaMaterializationError(f"Could not resolve media host {host}: {exc}") from exc
    if not addresses:
        raise MediaMaterializationError(f"Media host did not resolve: {host}")
    for item in addresses:
        address = ipaddress.ip_address(item[4][0])
        if not address.is_global:
            raise MediaMaterializationError(f"Media host resolves to a non-public address: {host}")
    return urllib.parse.urlunsplit(parsed), host


def _signature_ok(modality: str, mime: str, payload: bytes) -> bool:
    if not payload:
        return False
    if modality == "image":
        return (
            (mime == "image/jpeg" and payload.startswith(b"\xff\xd8\xff"))
            or (mime == "image/png" and payload.startswith(b"\x89PNG\r\n\x1a\n"))
            or (mime == "image/gif" and payload.startswith((b"GIF87a", b"GIF89a")))
            or (mime == "image/webp" and payload.startswith(b"RIFF") and payload[8:12] == b"WEBP")
        )
    if modality == "audio":
        return (
            (mime == "audio/mpeg" and (payload.startswith(b"ID3") or payload[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")))
            or (mime in {"audio/wav", "audio/x-wav"} and payload.startswith(b"RIFF") and payload[8:12] == b"WAVE")
            or (mime == "audio/flac" and payload.startswith(b"fLaC"))
            or (mime == "audio/ogg" and payload.startswith(b"OggS"))
            or (mime == "audio/mp4" and b"ftyp" in payload[:16])
            or (mime == "audio/aac" and payload[:2] == b"\xff\xf1")
        )
    if modality == "video":
        return (
            (mime in {"video/mp4", "video/quicktime"} and b"ftyp" in payload[:16])
            or (mime == "video/webm" and payload.startswith(b"\x1a\x45\xdf\xa3"))
        )
    return False


def materialize_media(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    host_allowlist: dict[str, list[str]],
    max_asset_bytes: int = DEFAULT_MAX_ASSET_BYTES,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    timeout_seconds: float = 15.0,
) -> dict[str, Any]:
    """Fetch only explicitly approved assets from exact per-dataset HTTPS host allowlists."""
    if not 1 <= max_asset_bytes <= DEFAULT_MAX_ASSET_BYTES:
        raise MediaMaterializationError("max_asset_bytes must be between 1 byte and 25 MiB.")
    if not 1 <= max_total_bytes <= DEFAULT_MAX_TOTAL_BYTES:
        raise MediaMaterializationError("max_total_bytes must be between 1 byte and 250 MiB.")
    if timeout_seconds <= 0 or timeout_seconds > 60:
        raise MediaMaterializationError("timeout_seconds must be in (0, 60].")
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MediaMaterializationError(f"Cannot read corpus manifest: {exc}") from exc
    records = manifest.get("records") if isinstance(manifest, dict) else None
    if not isinstance(records, list):
        raise MediaMaterializationError("Manifest must contain a records list.")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    opener = None
    total_bytes = 0
    results: list[dict[str, Any]] = []
    updated_records = []
    for record in records:
        updated = dict(record)
        assets_out = []
        source = (record.get("source_context") or {}).get("dataset_id", "")
        allowed = {str(host).lower().rstrip(".") for host in host_allowlist.get(source, [])}
        for index, asset in enumerate(record.get("media_assets") or []):
            item = dict(asset)
            if item.get("reference_type") != "remote_url" or not item.get("reference"):
                item["materialization_status"] = "not_fetchable_reference"
            elif not _approved(record):
                item["materialization_status"] = "blocked_approval_gate"
            elif item.get("modality") not in MIME_BY_MODALITY:
                item["materialization_status"] = "unsupported_modality"
            else:
                try:
                    url, host = _validated_url(str(item["reference"]), allowed)
                    if opener is None:
                        opener = urllib.request.build_opener(_NoRedirect)
                    request = urllib.request.Request(url, headers={"User-Agent": "AURORA-MediaMaterializer/1.0", "Accept": ", ".join(sorted(MIME_BY_MODALITY[item["modality"]]))})
                    try:
                        response = opener.open(request, timeout=timeout_seconds)
                    except urllib.error.HTTPError as exc:
                        raise MediaMaterializationError(f"HTTP status {exc.code}; redirects are not followed.") from exc
                    with response:
                        status = getattr(response, "status", 200)
                        if status != 200:
                            raise MediaMaterializationError(f"Unexpected HTTP status: {status}")
                        mime = response.headers.get_content_type().lower()
                        if mime not in MIME_BY_MODALITY[item["modality"]]:
                            raise MediaMaterializationError(f"Unexpected content type for {item['modality']}: {mime}")
                        length = response.headers.get("Content-Length")
                        if length and int(length) > max_asset_bytes:
                            raise MediaMaterializationError("Asset exceeds per-file byte limit.")
                        remaining = min(max_asset_bytes, max_total_bytes - total_bytes)
                        if remaining <= 0:
                            raise MediaMaterializationError("Total materialization byte budget exhausted.")
                        payload = response.read(remaining + 1)
                    if len(payload) > remaining:
                        raise MediaMaterializationError("Asset exceeds remaining materialization byte budget.")
                    if not _signature_ok(item["modality"], mime, payload):
                        raise MediaMaterializationError("Media signature does not match its declared MIME type.")
                    digest = hashlib.sha256(payload).hexdigest()
                    ext = mimetypes.guess_extension(mime) or ".bin"
                    safe_id = hashlib.sha256(f"{record.get('sample_id','')}/{index}/{digest}".encode()).hexdigest()[:24]
                    relative = f"{safe_id}{ext}"
                    destination = root / relative
                    temporary = destination.with_suffix(destination.suffix + ".part")
                    temporary.write_bytes(payload)
                    temporary.replace(destination)
                    total_bytes += len(payload)
                    item.update({"materialization_status": "materialized", "artifact_ref": relative, "sha256": digest, "byte_length": len(payload), "mime_type": mime, "host": host})
                except (OSError, ValueError, urllib.error.URLError, MediaMaterializationError) as exc:
                    item["materialization_status"] = "rejected"
                    item["materialization_error"] = str(exc)[:500]
            assets_out.append(item)
            results.append({"sample_id": record.get("sample_id"), "modality": item.get("modality"), "status": item.get("materialization_status")})
        updated["media_assets"] = assets_out
        updated_records.append(updated)

    output_manifest = dict(manifest)
    output_manifest["records"] = updated_records
    output_manifest["training_approved"] = False
    output_manifest["training_started"] = False
    output_manifest["media_materialization"] = {
        "pipeline": "AURORA_MEDIA_MATERIALIZER_V1",
        "assets_attempted": len(results),
        "assets_materialized": sum(x["status"] == "materialized" for x in results),
        "assets_blocked_or_rejected": sum(x["status"] in {"blocked_approval_gate", "rejected"} for x in results),
        "bytes_materialized": total_bytes,
        "training_approved": False,
        "training_started": False,
    }
    (root / "materialized_manifest.json").write_text(json.dumps(output_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = dict(output_manifest["media_materialization"])
    report["results"] = results
    (root / "materialization_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
