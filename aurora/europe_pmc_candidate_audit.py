"""Integrity and policy audit for staged Europe PMC text candidates."""
from __future__ import annotations
import hashlib, json, re
from pathlib import Path
from typing import Any

ALLOWED = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
}
HEX64 = re.compile(r"^[0-9a-f]{64}$")

def audit_europe_pmc_candidates(candidate_file: str | Path, corpus_root: str | Path) -> dict[str, Any]:
    source = Path(candidate_file)
    root = Path(corpus_root).resolve()
    errors: list[dict[str, str]] = []
    checked = 0
    seen: set[str] = set()
    seen_paths: set[str] = set()
    total_bytes = 0
    if not source.is_file():
        raise ValueError("Candidate JSONL file does not exist.")
    for line_no, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            errors.append({"line": str(line_no), "reason": "invalid_json"})
            continue
        if not isinstance(row, dict):
            errors.append({"line": str(line_no), "reason": "record_not_object"})
            continue
        sample_id = row.get("sample_id")
        def fail(reason: str) -> None:
            errors.append({"sample_id": str(sample_id or ""), "line": str(line_no), "reason": reason})
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            fail("missing_or_duplicate_sample_id")
            continue
        seen.add(sample_id)
        license_id = row.get("license")
        if license_id not in ALLOWED or row.get("license_url") != ALLOWED.get(license_id):
            fail("unsupported_or_inconsistent_license_evidence")
            continue
        if row.get("article_xml_license_matches_metadata") is not True:
            fail("article_xml_license_match_not_confirmed")
            continue
        if row.get("training_approved") is not False or row.get("training_status") != "not_assessed_not_approved":
            fail("candidate_must_remain_not_training_approved")
            continue
        if row.get("privacy_status") != "automated_screen_pass_requires_external_review":
            fail("privacy_review_must_remain_pending_external_review")
            continue
        if row.get("rights_status") != "pending_exact_sample_permission_review":
            fail("rights_status_not_pending_review")
            continue
        digest, xml_digest = row.get("content_sha256"), row.get("source_xml_sha256")
        if not isinstance(digest, str) or not HEX64.fullmatch(digest) or not isinstance(xml_digest, str) or not HEX64.fullmatch(xml_digest):
            fail("invalid_content_or_source_hash_format")
            continue
        pmcid = row.get("pmcid")
        if not isinstance(pmcid, str) or not re.fullmatch(r"PMC[1-9][0-9]{2,12}", pmcid):
            fail("invalid_pmcid")
            continue
        if sample_id != f"europe-pmc-{pmcid.lower()}":
            fail("sample_id_pmcid_mismatch")
            continue
        if row.get("source_url") != f"https://europepmc.org/article/PMC/{pmcid}":
            fail("source_url_pmcid_mismatch")
            continue
        relative = row.get("relative_path")
        if not isinstance(relative, str) or not relative.strip():
            fail("missing_relative_path")
            continue
        if relative in seen_paths:
            fail("duplicate_candidate_path")
            continue
        seen_paths.add(relative)
        target = (root / relative).resolve()
        if root not in target.parents or not target.is_file():
            fail("candidate_path_missing_or_escapes_root")
            continue
        raw = target.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            fail("content_sha256_mismatch")
            continue
        if len(raw) != row.get("byte_count"):
            fail("byte_count_mismatch")
            continue
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            fail("candidate_not_utf8")
            continue
        if row.get("provider") != "Europe PMC" or not row.get("source_id") or not str(row.get("pmcid", "")).startswith("PMC"):
            fail("missing_source_provenance")
            continue
        checked += 1
        total_bytes += len(raw)
    status = ("no_candidates_staged" if checked == 0 and not errors else ("audit_passed_candidates_still_not_training_approved" if not errors else "audit_blocked_integrity_or_policy_errors"))
    return {
        "schema_version": 1,
        "pipeline": "AURORA_EUROPE_PMC_CANDIDATE_AUDIT_V1",
        "status": status,
        "records_checked": checked,
        "candidate_count": len(seen),
        "records_rejected": len(errors),
        "verified_text_bytes": total_bytes,
        "errors": errors,
        "training_approved": False,
        "training_started": False,
        "weights_changed": False,
        "note": "This audit checks file integrity and required provenance/policy fields only. It does not authenticate licensors, establish legal permission, certify privacy, or approve training."
    }
