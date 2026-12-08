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
    if isinstance(claim, (list, tuple)):
        # Hub cardData may serialize a single SPDX claim as a one-item array.
        # Multiple claims are ambiguous and remain excluded.
        if len(claim) != 1 or not isinstance(claim[0], str):
            return {"license": None, "training_candidate": False, "reason": "ambiguous_multiple_license_claims"}
        claim = claim[0]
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

def classify_source_metadata(license_claim: Any, card_text: Any = "",
                             upstream_license_claim: Any = None,
                             gated: bool = False, private: bool = False) -> dict[str, Any]:
    """Conservatively classify Hub metadata plus known upstream terms."""
    if gated or private:
        return {"license": None, "training_candidate": False, "reason": "gated_or_private_source"}
    combined = (str(upstream_license_claim or "") + "\n" + str(card_text or "")).lower()
    share_alike = ("cc-by-sa", "cc by-sa", "cc by sa", "attribution share alike", "share-alike")
    if any(marker in combined for marker in share_alike):
        return {"license": None, "training_candidate": False, "reason": "share_alike_or_upstream_license_requires_separate_compatibility"}
    restricted = ("non-commercial", "non commercial", "no derivatives", "no-derivatives", "research only", "all rights reserved")
    if any(marker in combined for marker in restricted):
        return {"license": None, "training_candidate": False, "reason": "restricted_or_ambiguous_dataset_card_terms"}
    return classify_source_license(license_claim)
