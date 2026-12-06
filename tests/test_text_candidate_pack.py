import hashlib
import json
from pathlib import Path

from aurora.text_candidate_pack import build_text_candidate_pack


def test_candidate_pack_stages_text_with_provenance_but_never_approves(tmp_path):
    source = tmp_path / "wiki.jsonl"
    text = "An externally authored scientific explanation. " * 12
    source.write_text(json.dumps({
        "source": "Wikipedia", "source_id": "wikipedia:123", "title": "Science",
        "article_url": "https://en.wikipedia.org/wiki/Science",
        "content": text, "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "license": "CC BY-SA 4.0",
    }) + "\n", encoding="utf-8")
    output = tmp_path / "pack"
    report = build_text_candidate_pack([source], output)
    manifest = json.loads((output / "candidate-manifest.json").read_text())
    assert report["candidate_count"] == 1
    assert report["total_candidate_bytes"] == len(text.encode())
    assert report["source_counts"]["Wikipedia"] == 1
    assert manifest["training_approved"] is False
    assert manifest["training_manifest_created"] is False
    row = manifest["samples"][0]
    assert row["split"] is None
    assert row["rights_status"] == "pending_external_review"
    assert (output / row["path"]).read_text() == text


def test_candidate_pack_excludes_metadata_only_records(tmp_path):
    source = tmp_path / "metadata.jsonl"
    source.write_text(json.dumps({
        "provider": "OpenAlex", "source_id": "openalex:abc",
        "title": "Paper title", "landing_url": "https://example.org/paper",
        "metadata_only": True, "full_text_fetched": False,
    }) + "\n", encoding="utf-8")
    report = build_text_candidate_pack([source], tmp_path / "pack")
    assert report["candidate_count"] == 0
    assert report["skipped_counts"]["metadata_only"] == 1


def test_candidate_pack_resolves_europe_pmc_text_relative_to_source_file(tmp_path):
    source_dir = tmp_path / "europe-pmc"
    (source_dir / "candidates").mkdir(parents=True)
    text = "Full text article section with sufficient content. " * 12
    rel = "candidates/article.txt"
    (source_dir / rel).write_text(text, encoding="utf-8")
    source = source_dir / "fulltext-candidates.jsonl"
    source.write_text(json.dumps({
        "source_id": "europe-pmc:PMC1234", "provider": "Europe PMC",
        "title": "Research article", "source_url": "https://europepmc.org/article/PMC/PMC1234",
        "relative_path": rel, "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "license": "CC-BY-4.0", "privacy_status": "automated_screen_pass_requires_external_review",
    }) + "\n", encoding="utf-8")
    report = build_text_candidate_pack([source], tmp_path / "pack")
    assert report["candidate_count"] == 1


def test_candidate_pack_quarantines_privacy_patterns_without_copying_text(tmp_path):
    source = tmp_path / "source.jsonl"
    text = "Contact researcher at person@example.org. " + ("Additional text. " * 20)
    source.write_text(json.dumps({
        "source_id": "source:privacy", "content": text,
        "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }) + "\n", encoding="utf-8")
    output = tmp_path / "pack"
    report = build_text_candidate_pack([source], output)
    quarantine = json.loads((output / "candidate-quarantine.json").read_text())
    assert report["candidate_count"] == 0
    assert quarantine[0]["reason"] == "privacy_pattern_quarantine"
    assert not list((output / "candidates").glob("*.txt"))



def manifest_sample_id(pack: Path) -> str:
    manifest = json.loads((pack / "candidate-manifest.json").read_text())
    return manifest["samples"][0]["sample_id"]

def test_candidate_pack_deduplicates_exact_content(tmp_path):
    source = tmp_path / "source.jsonl"
    text = "The same content from independent source records. " * 12
    rows = [
        {"source_id": "source:1", "content": text},
        {"source_id": "source:2", "content": text},
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    report = build_text_candidate_pack([source], tmp_path / "pack")
    assert report["candidate_count"] == 1
    assert report["skipped_counts"]["duplicate_content"] == 1
    duplicates = json.loads((tmp_path / "pack" / "duplicate-provenance.json").read_text())
    assert duplicates[0]["duplicate_source_id"] == "source:2"
    assert duplicates[0]["duplicate_of_sample_id"] == manifest_sample_id(tmp_path / "pack")


def test_candidate_pack_counts_malformed_jsonl_rows_without_crashing(tmp_path):
    source = tmp_path / "mixed.jsonl"
    text = "A valid text candidate with enough material. " * 10
    valid = {"source_id": "source:valid", "content": text}
    source.write_text("{not-json}\n" + json.dumps(valid) + "\n", encoding="utf-8")
    report = build_text_candidate_pack([source], tmp_path / "pack")
    assert report["candidate_count"] == 1
    assert report["skipped_counts"]["malformed_jsonl_line:1"] == 1


def test_candidate_pack_converts_wikidata_structured_claims_to_text_and_keeps_references(tmp_path):
    source = tmp_path / "wikidata.jsonl"
    row = {
        "source": "Wikidata", "source_id": "wikidata:Q42", "entity_id": "Q42",
        "entity_url": "https://www.wikidata.org/wiki/Q42",
        "label": "Example entity", "description": "A sufficiently described example entity.",
        "content": "Entity: Example entity\nDescription: A sufficiently described example entity.\ninstance of: example class\ncountry: Example country\nfield of work: Scientific research\nreference URL: https://example.org/source\nAdditional structured claim: another sufficiently long value for corpus content.",
        "statement_count": 1, "reference_urls": ["https://example.org/source"],
        "license": "CC0-1.0 for Wikidata structured data",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "evidence_status": "references_present_not_independently_verified",
        "knowledge_status": "source_attributed_pending_independent_claim_verification",
    }
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    output = tmp_path / "pack"
    report = build_text_candidate_pack([source], output)
    manifest = json.loads((output / "candidate-manifest.json").read_text())
    assert report["candidate_count"] == 1
    sample = manifest["samples"][0]
    sidecar = json.loads((output / sample["provenance_path"]).read_text())
    assert sample["source_id"] == "wikidata:Q42"
    assert sample["license"] == "CC0-1.0 for Wikidata structured data"
    assert sidecar["entity_id"] == "Q42"
    assert sidecar["reference_urls"] == ["https://example.org/source"]
    assert sidecar["evidence_status"] == "references_present_not_independently_verified"
    assert sample["training_approved"] is False


def test_candidate_pack_quarantines_exposed_credentials_without_copying_text(tmp_path):
    source = tmp_path / "credentials.jsonl"
    token = "ghp_" + "A" * 36
    text = "Example configuration accidentally contains token " + token + ". " + ("Documentation text. " * 20)
    source.write_text(json.dumps({
        "source_id": "source:credential",
        "content": text,
    }) + "\n", encoding="utf-8")
    output = tmp_path / "pack"
    report = build_text_candidate_pack([source], output)
    quarantine = json.loads((output / "candidate-quarantine.json").read_text())
    assert report["candidate_count"] == 0
    assert quarantine[0]["reason"] == "privacy_pattern_quarantine"
    assert "github_access_token" in quarantine[0]["flags"]
    assert not list((output / "candidates").glob("*.txt"))



def test_candidate_pack_preserves_short_text_and_metadata_only_as_ledger_entries(tmp_path):
    source = tmp_path / "mixed.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in [
        {"source_id": "source:short", "content": "tiny"},
        {"source_id": "source:metadata", "metadata_only": True, "title": "Only metadata"},
    ]), encoding="utf-8")
    output = tmp_path / "pack"
    report = build_text_candidate_pack([source], output)
    ledger = json.loads((output / "intake-ledger.json").read_text())
    assert report["candidate_count"] == 0
    assert {item["learning_label"] for item in ledger} == {
        "low_signal_or_size_review", "insufficient_text_for_assessment"
    }
    assert all(item["training_eligible"] is False for item in ledger)


def test_candidate_pack_retains_private_material_as_restricted_reference_only(tmp_path):
    source = tmp_path / "private.jsonl"
    text = "Contact person@example.org for details. " + ("Research text. " * 20)
    source.write_text(json.dumps({"source_id": "source:private", "content": text}) + "\n", encoding="utf-8")
    output = tmp_path / "pack"
    build_text_candidate_pack([source], output)
    ledger = json.loads((output / "intake-ledger.json").read_text())
    assert ledger[0]["learning_label"] == "sensitive_private_do_not_train"
    assert ledger[0]["intake_status"] == "retained_restricted_quarantine_reference"
    assert not list((output / "candidates").glob("*.txt"))


def test_candidate_pack_records_good_bad_ugly_as_unclassified_until_evidence_exists(tmp_path):
    source = tmp_path / "plain.jsonl"
    text = "A neutral text record with enough content for assessment. " * 8
    source.write_text(json.dumps({"source_id": "source:plain", "content": text}) + "\n", encoding="utf-8")
    output = tmp_path / "pack"
    build_text_candidate_pack([source], output)
    manifest = json.loads((output / "candidate-manifest.json").read_text())
    assert manifest["samples"][0]["good_bad_ugly"] == "unclassified"
    assert manifest["samples"][0]["truth_status"] == "unverified"
    assert manifest["samples"][0]["training_approved"] is False


def test_candidate_pack_quarantines_upstream_privacy_pending_text_and_keeps_rights_receipt(tmp_path):
    source = tmp_path / "community.jsonl"
    text = "Community answer with substantial explanatory material. " * 12
    source.write_text(json.dumps({
        "source_id": "stackexchange:biology:question:123",
        "source": "Stack Exchange",
        "source_url": "https://biology.stackexchange.com/questions/123",
        "content": text,
        "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "content_license": "CC BY-SA 4.0",
        "license_url": "https://stackoverflow.com/help/licensing",
        "privacy_status": "needs_content_screening",
        "possible_personal_data": True,
    }) + "\n", encoding="utf-8")
    output = tmp_path / "pack"
    report = build_text_candidate_pack([source], output)
    quarantine = json.loads((output / "candidate-quarantine.json").read_text())
    assert report["candidate_count"] == 0
    assert quarantine[0]["reason"] == "upstream_privacy_review_required"
    assert quarantine[0]["license"] == "CC BY-SA 4.0"
    assert quarantine[0]["source_url"].endswith("/123")
    assert not list((output / "candidates").glob("*.txt"))



def test_candidate_pack_locally_screens_docs_marked_for_candidate_pack_screening(tmp_path):
    source = tmp_path / "official-docs.jsonl"
    text = "A clean technical explanation of scientific methods and concepts. " * 12
    source.write_text(json.dumps({
        "source_id": "github-docs:example:clean",
        "source": "Official documentation",
        "content": text,
        "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "privacy_status": "automated_pattern_screen_pending_candidate_pack",
        "license": "MIT",
    }) + "\n", encoding="utf-8")
    output = tmp_path / "pack"
    report = build_text_candidate_pack([source], output)
    manifest = json.loads((output / "candidate-manifest.json").read_text())
    assert report["candidate_count"] == 1
    sample = manifest["samples"][0]
    sidecar = json.loads((output / sample["provenance_path"]).read_text())
    assert sidecar["upstream_privacy_status"] == "automated_pattern_screen_pending_candidate_pack"
    assert sidecar["privacy_status"] == "automated_pattern_screen_pass_requires_external_review"
    assert sample["training_approved"] is False


def test_candidate_pack_quarantines_wikibooks_pending_privacy_screen(tmp_path):
    source = tmp_path / "wikibooks.jsonl"
    text = "A multilingual educational explanation with enough detail. " * 12
    source.write_text(json.dumps({
        "source_id": "wikibooks:en:123:456",
        "source": "en.Wikibooks",
        "source_url": "https://en.wikibooks.org/wiki/Example",
        "content": text,
        "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "license": "CC-BY-SA-4.0_OR_GFDL_PROJECT_DEFAULT",
        "privacy_status": "automated_pattern_screen_pending",
    }) + "\\n", encoding="utf-8")
    output = tmp_path / "pack"
    report = build_text_candidate_pack([source], output)
    quarantine = json.loads((output / "candidate-quarantine.json").read_text())
    ledger = json.loads((output / "intake-ledger.json").read_text())
    assert report["candidate_count"] == 0
    assert quarantine[0]["reason"] == "upstream_privacy_review_required"
    assert quarantine[0]["license"] == "CC-BY-SA-4.0_OR_GFDL_PROJECT_DEFAULT"
    assert ledger[0]["intake_status"] == "retained_restricted_quarantine_reference"
    assert not list((output / "candidates").glob("*.txt"))
