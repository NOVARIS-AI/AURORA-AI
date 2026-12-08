"""Measure text-candidate volume by declared licence without granting training approval.

The report is a source-volume estimate and conservative metadata screen only.
It never creates a training manifest or rights receipt.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any


_STRICT_LICENSE_PATTERNS = (
    (re.compile(r"\\bcc0(?:-1\\.0|\\s+1\\.0(?:\\s+universal)?)\\b", re.I), "CC0-1.0"),
    (re.compile(r"\\bpublic[ -]domain\\b", re.I), "Public Domain (declared)"),
    (re.compile(r"\\bmit(?: license)?\\b", re.I), "MIT"),
    (re.compile(r"\\bapache(?: license)?[ -]?2\\.0\\b", re.I), "Apache-2.0"),
    (re.compile(r"\\bbsd[ -]?(?:2|3)[ -]?clause\\b", re.I), "BSD-2/3-Clause"),
    (re.compile(r"\\bisc license\\b", re.I), "ISC"),
    (re.compile(r"\\bunlicense\\b", re.I), "Unlicense"),
    (re.compile(r"\\b0bsd\\b", re.I), "0BSD"),
)
_ATTRIBUTION_PATTERN = re.compile(r"\\bcc[ -]?by(?:[ -]?4\\.0|\\s+4\\.0)\\b", re.I)


def _classify_license(value: Any) -> tuple[str, str]:
    if not isinstance(value, str) or not value.strip():
        return "unknown_or_missing", "unknown"
    for pattern, canonical in _STRICT_LICENSE_PATTERNS:
        if pattern.search(value):
            return "permissive_declared_candidate", canonical
    if _ATTRIBUTION_PATTERN.search(value):
        return "attribution_required_candidate", "CC-BY-4.0"
    if re.search(r"cc[ -]?by[ -]?sa|gfdl|creative commons.*share.?alike", value, re.I):
        return "share_alike_or_copyleft_not_in_fast_lane", "share-alike/copyleft"
    return "unknown_or_unlisted_not_in_fast_lane", "unlisted"


def _safe_file(root: Path, relative: Any) -> Path:
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("candidate path is missing")
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"unsafe candidate path: {relative}")
    path = (root / Path(*rel.parts)).resolve()
    if root.resolve() not in path.parents or not path.is_file():
        raise ValueError(f"candidate path is missing or escapes pack: {relative}")
    return path


def audit_text_source_volume(candidate_pack: str | Path, *, target_tokens: int = 1_400_000_000) -> dict[str, Any]:
    root = Path(candidate_pack).resolve()
    manifest_path = root / "candidate-manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read candidate manifest: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported candidate manifest schema")
    rows = manifest.get("samples")
    if not isinstance(rows, list):
        raise ValueError("Candidate manifest samples must be a list")

    groups: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "samples": 0, "bytes": 0, "sources": set(), "canonical_licenses": Counter()
    })
    totals = Counter()
    issues: list[dict[str, str]] = []
    verified_rows = 0
    for row in rows:
        if not isinstance(row, dict):
            issues.append({"reason": "invalid_manifest_row"})
            continue
        sample_id = row.get("sample_id")
        try:
            path = _safe_file(root, row.get("path"))
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if digest != row.get("content_sha256") or len(raw) != row.get("byte_count"):
                raise ValueError("payload_hash_or_size_mismatch")
            sidecar = _safe_file(root, row.get("provenance_path"))
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError("invalid_provenance_sidecar")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            issues.append({"sample_id": str(sample_id or "unknown"), "reason": str(exc)[:180]})
            continue
        verified_rows += 1
        license_class, canonical = _classify_license(metadata.get("license") or row.get("license"))
        source = str(row.get("source") or metadata.get("source") or "unknown")
        group = groups[license_class]
        group["samples"] += 1
        group["bytes"] += len(raw)
        group["sources"].add(source)
        group["canonical_licenses"][canonical] += 1
        totals[license_class + "_samples"] += 1
        totals[license_class + "_bytes"] += len(raw)

    report_groups = {}
    for name, value in sorted(groups.items()):
        report_groups[name] = {
            "samples": value["samples"],
            "bytes": value["bytes"],
            "sources": sorted(value["sources"]),
            "declared_license_labels": dict(sorted(value["canonical_licenses"].items())),
        }
    permissive_bytes = totals["permissive_declared_candidate_bytes"]
    attribution_bytes = totals["attribution_required_candidate_bytes"]
    return {
        "schema_version": 1,
        "report_type": "aurora_text_source_volume_audit",
        "status": "measured" if not issues else "measured_with_integrity_issues",
        "candidate_pack": str(root),
        "manifest_candidate_count": len(rows),
        "payloads_hash_and_size_verified": verified_rows,
        "integrity_issue_count": len(issues),
        "integrity_issues": issues[:100],
        "by_license_class": report_groups,
        "volume": {
            "strict_permissive_declared_candidate_bytes": permissive_bytes,
            "attribution_required_candidate_bytes": attribution_bytes,
            "combined_known_license_candidate_bytes": permissive_bytes + attribution_bytes,
            "all_verified_candidate_bytes": sum(int(group["bytes"]) for group in groups.values()),
            "target_training_tokens": target_tokens,
            "exact_token_count": None,
            "exact_token_count_note": "Run the versioned SentencePiece tokenizer over the selected files to obtain an exact count.",
        },
        "policy": {
            "permissive_declared_candidate_is_not_legal_clearance": True,
            "attribution_required_candidates_are_separately_counted": True,
            "unknown_and_share_alike_sources_are_not_in_fast_lane": True,
            "no_rights_receipts_created": True,
            "no_training_manifest_created": True,
            "training_authorized": False,
            "training_started": False,
            "weights_changed": False,
            "note": "This automated report measures bytes and screens declared licence labels. It does not authenticate source declarations, establish rights to underlying works, assess every exception, or approve training."
        },
        "next_step": "Use this report to prioritize large, clearly licensed sources; then perform exact-hash and source-isolated corpus preparation.",
    }


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-pack", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target-tokens", type=int, default=1_400_000_000)
    args = parser.parse_args()
    if args.target_tokens < 1:
        parser.error("--target-tokens must be positive")
    report = audit_text_source_volume(args.candidate_pack, target_tokens=args.target_tokens)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
