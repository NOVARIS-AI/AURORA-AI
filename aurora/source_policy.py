"""Lightweight automatic dataset licence filter.

Conservative routing heuristic, not legal advice or a rights guarantee.
Only exact, permissive identifiers are candidates; all other claims are excluded
from training by default while remaining available for discovery reporting.
"""
from __future__ import annotations
import re
from typing import Any

_ALLOWED = {
    "apache-2.0": "Apache-2.0",
    "mit": "MIT",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "cc0-1.0": "CC0-1.0",
    "cc-by-4.0": "CC-BY-4.0",
}
_ALIASES = {
    "apache 2.0": "apache-2.0",
    "apache license 2.0": "apache-2.0",
    "mit license": "mit",
    "bsd 3-clause": "bsd-3-clause",
    "bsd 2-clause": "bsd-2-clause",
    "cc by 4.0": "cc-by-4.0",
    "creative commons attribution 4.0": "cc-by-4.0",
    "cc0": "cc0-1.0",
    "cc0 1.0": "cc0-1.0",
}

def classify_source_license(claim: Any) -> dict[str, Any]:
    """Return a conservative training-candidate decision from a declared licence."""
    if not isinstance(claim, str) or not claim.strip():
        return {"license": None, "training_candidate": False, "reason": "missing_or_unverified_license"}
    raw = claim.strip().lower()
    if any(marker in raw for marker in ("verify", "unknown", "mixed", "per-item", "underlying", "pending", "release-specific", "non-commercial", "nc-", "nd-", "research only")):
        return {"license": None, "training_candidate": False, "reason": "qualified_or_restricted_license_claim"}
    normalized = "-".join(raw.replace("_", " ").split())
    normalized = _ALIASES.get(raw, normalized)
    if normalized in _ALLOWED:
        return {"license": _ALLOWED[normalized], "training_candidate": True, "reason": "exact_permissive_license_allowlist_match"}
    return {"license": None, "training_candidate": False, "reason": "license_not_on_permissive_allowlist"}
