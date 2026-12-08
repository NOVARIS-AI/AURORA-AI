from aurora.source_policy import classify_source_license

def test_exact_permissive_licenses_are_candidates():
    for license_id in ("MIT", "Apache-2.0", "CC0-1.0", "CC-BY-4.0", "BSD-3-Clause"):
        result = classify_source_license(license_id)
        assert result["training_candidate"] is True
        assert result["license"] == license_id

def test_unclear_compound_and_restrictive_claims_are_excluded():
    claims = (None, "verify exact dataset card", "CC-BY-4.0 declared; verify upstream",
              "CC-BY-NC-4.0", "ODC-By-1.0", "mixed_per_item", "custom")
    for claim in claims:
        result = classify_source_license(claim)
        assert result["training_candidate"] is False
        assert result["reason"]
