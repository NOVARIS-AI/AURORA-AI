import hashlib, json
from aurora.europe_pmc_candidate_audit import audit_europe_pmc_candidates

def _fixture(tmp_path):
    root=tmp_path/"ocean"
    (root/"candidates").mkdir(parents=True)
    content=("Scientific text. " * 60).encode()
    path=root/"candidates"/"sample.txt"
    path.write_bytes(content)
    row={
      "sample_id":"europe-pmc-pmc12345",
      "source_id":"europepmc:PMC:12345",
      "pmcid":"PMC12345",
      "provider":"Europe PMC",
      "license":"CC-BY-4.0",
      "license_url":"https://creativecommons.org/licenses/by/4.0/",
      "article_xml_license_matches_metadata":True,
      "content_sha256":hashlib.sha256(content).hexdigest(),
      "source_xml_sha256":"a"*64,
      "byte_count":len(content),
      "relative_path":"candidates/sample.txt",
      "source_url":"https://europepmc.org/article/PMC/PMC12345",
      "privacy_status":"automated_screen_pass_requires_external_review",
      "rights_status":"pending_exact_sample_permission_review",
      "training_status":"not_assessed_not_approved",
      "training_approved":False
    }
    manifest=root/"fulltext-candidates.jsonl"
    manifest.write_text(json.dumps(row)+"\n",encoding="utf-8")
    return root,manifest,row

def test_candidate_audit_checks_hash_and_preserves_pending_status(tmp_path):
    root,manifest,row=_fixture(tmp_path)
    report=audit_europe_pmc_candidates(manifest,root)
    assert report["records_checked"]==1
    assert report["records_rejected"]==0
    assert report["training_approved"] is False
    assert "still_not_training_approved" in report["status"]

def test_candidate_audit_blocks_tampered_text(tmp_path):
    root,manifest,row=_fixture(tmp_path)
    (root/row["relative_path"]).write_text("tampered",encoding="utf-8")
    report=audit_europe_pmc_candidates(manifest,root)
    assert report["records_checked"]==0
    assert report["errors"][0]["reason"]=="content_sha256_mismatch"

def test_candidate_audit_blocks_false_training_approval(tmp_path):
    root,manifest,row=_fixture(tmp_path)
    row["training_approved"]=True
    manifest.write_text(json.dumps(row)+"\n",encoding="utf-8")
    report=audit_europe_pmc_candidates(manifest,root)
    assert report["records_rejected"]==1
    assert report["errors"][0]["reason"]=="candidate_must_remain_not_training_approved"

def test_candidate_audit_blocks_licence_url_mismatch(tmp_path):
    root,manifest,row=_fixture(tmp_path)
    row["license_url"]="https://example.org/license"
    manifest.write_text(json.dumps(row)+"\n",encoding="utf-8")
    report=audit_europe_pmc_candidates(manifest,root)
    assert report["errors"][0]["reason"]=="unsupported_or_inconsistent_license_evidence"

def test_candidate_audit_requires_external_privacy_review(tmp_path):
    root,manifest,row=_fixture(tmp_path)
    row["privacy_status"]="approved"
    manifest.write_text(json.dumps(row)+"\n",encoding="utf-8")
    report=audit_europe_pmc_candidates(manifest,root)
    assert report["errors"][0]["reason"]=="privacy_review_must_remain_pending_external_review"

def test_candidate_audit_reports_empty_candidate_manifest_without_false_pass(tmp_path):
    root,manifest,row=_fixture(tmp_path)
    manifest.write_text("",encoding="utf-8")
    report=audit_europe_pmc_candidates(manifest,root)
    assert report["status"]=="no_candidates_staged"
    assert report["records_checked"]==0

def test_candidate_audit_checks_pmcid_and_source_url_consistency(tmp_path):
    root,manifest,row=_fixture(tmp_path)
    row["source_url"]="https://example.org/not-the-article"
    manifest.write_text(json.dumps(row)+"\n",encoding="utf-8")
    report=audit_europe_pmc_candidates(manifest,root)
    assert report["errors"][0]["reason"]=="source_url_pmcid_mismatch"
