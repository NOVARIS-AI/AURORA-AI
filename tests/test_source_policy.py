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

def test_source_metadata_excludes_share_alike_and_upstream_terms():
    from aurora.source_policy import classify_source_metadata
    vision = classify_source_metadata("cc-by-sa-4.0", "AI2D diagram dataset")
    table = classify_source_metadata("cc-by-4.0", "Creative Commons Attribution Share Alike 4.0 International")
    mirror = classify_source_metadata("cc-by-4.0", "unchanged copy", "CC BY-SA 4.0 upstream")
    assert not vision["training_candidate"]
    assert not table["training_candidate"]
    assert not mirror["training_candidate"]

def test_source_metadata_excludes_gated_and_private_sources():
    from aurora.source_policy import classify_source_metadata
    assert not classify_source_metadata("MIT", gated=True)["training_candidate"]
    assert not classify_source_metadata("MIT", private=True)["training_candidate"]

def test_single_item_hub_license_array_is_normalized_but_mixed_arrays_are_not():
    from aurora.source_policy import classify_source_license
    assert classify_source_license(["cc-by-4.0"])["training_candidate"] is True
    mixed = classify_source_license(["cc-by-4.0", "cc-by-nc-4.0"])
    assert mixed["training_candidate"] is False
    assert mixed["reason"] == "ambiguous_multiple_license_claims"
