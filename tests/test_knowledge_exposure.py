import hashlib
import json

import pytest

from aurora.knowledge_exposure import KnowledgeExposureError, build_knowledge_exposure


def _crawl_fixture(tmp_path, text=None):
    text = text or (
        "This is a sufficiently long public educational article about biology. "
        "It describes cells, scientific observations, experiments, and evidence. "
        "Different researchers may disagree about the interpretation of some findings. "
        "A careful reader should compare methods and preserve uncertainty."
    )
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    pages = tmp_path / "pages"
    pages.mkdir()
    (pages / f"{digest}.txt").write_text(text, encoding="utf-8")
    url = "https://example.org/biology"
    document = {
        "url": url, "host": "example.org", "title": "Biology article",
        "fetched_at": "2026-12-06T00:00:00+00:00", "content_sha256": digest,
        "text": text, "crawl_depth": 0, "content_type": "text/html",
        "robots_allowed": True, "review_status": "raw_pending_aaia",
        "training_eligible": False, "staged_text_path": f"pages/{digest}.txt",
    }
    corpus = tmp_path / "raw-ocean-corpus.jsonl"
    corpus.write_text(json.dumps(document) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 1, "crawler": "aurora_knowledge_ocean_crawler_v1",
        "allowed_domains": ["example.org"], "documents": [{
            "url": url, "content_sha256": digest,
            "staged_text_path": f"pages/{digest}.txt",
        }], "raw_corpus_path": str(corpus),
    }
    path = tmp_path / "crawl-manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_exposure_does_not_require_page_by_page_approval(tmp_path):
    manifest = _crawl_fixture(tmp_path)
    report = build_knowledge_exposure(manifest, output_dir=tmp_path / "exposure")
    assert report["observation_count"] == 1
    assert report["available_for_exposure"] == 1
    assert report["human_approval_required_for_each_page"] is False
    ledger = (tmp_path / "exposure" / "knowledge-exposure-ledger.jsonl").read_text()
    observation = json.loads(ledger.splitlines()[0])
    assert observation["epistemic_status"]["truth_status"] == "unassessed"
    assert observation["learning_routes"]["weight_update_allowed"] is False
    assert observation["learning_routes"]["page_by_page_human_approval_required_for_exposure"] is False


def test_exposure_preserves_disagreement_as_unverified_observation(tmp_path):
    manifest = _crawl_fixture(tmp_path)
    build_knowledge_exposure(manifest, output_dir=tmp_path / "exposure")
    observation = json.loads((tmp_path / "exposure" / "knowledge-exposure-ledger.jsonl").read_text().splitlines()[0])
    assert observation["epistemic_status"]["claim_status"] == "source_assertions_not_verified"
    assert observation["epistemic_status"]["preserve_as_counterevidence"] is True


def test_obvious_personal_data_is_quarantined_not_silently_exposed(tmp_path):
    text = (
        "A public article with enough ordinary words to pass basic checks. "
        "This article contains contact@example.org and discusses research methods, "
        "observations, evidence, and a range of educational subjects."
    )
    manifest = _crawl_fixture(tmp_path, text=text)
    report = build_knowledge_exposure(manifest, output_dir=tmp_path / "exposure")
    assert report["quarantined_for_privacy_review"] == 1
    observation = json.loads((tmp_path / "exposure" / "knowledge-exposure-ledger.jsonl").read_text().splitlines()[0])
    assert observation["learning_routes"]["exposure"] == "quarantined_privacy_review"


def test_tampered_source_bytes_are_rejected(tmp_path):
    manifest = _crawl_fixture(tmp_path)
    page = next((tmp_path / "pages").glob("*.txt"))
    page.write_text("tampered", encoding="utf-8")
    with pytest.raises(KnowledgeExposureError, match="Staged bytes mismatch"):
        build_knowledge_exposure(manifest, output_dir=tmp_path / "exposure")


def test_source_profiles_are_context_not_truth_or_rights(tmp_path):
    manifest = _crawl_fixture(tmp_path)
    profiles = tmp_path / "profiles.json"
    profiles.write_text(json.dumps({"domains": {"example.org": {
        "source_type": "research_repository", "evidence_role": "research_record"
    }}}), encoding="utf-8")
    build_knowledge_exposure(manifest, output_dir=tmp_path / "exposure", source_profiles_path=profiles)
    observation = json.loads((tmp_path / "exposure" / "knowledge-exposure-ledger.jsonl").read_text().splitlines()[0])
    assert observation["source"]["source_type"] == "research_repository"
    assert observation["epistemic_status"]["truth_status"] == "unassessed"
    assert observation["learning_routes"]["training_eligibility"] == "not_assessed"
