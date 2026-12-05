import json

import pytest

from aurora.evidence_review import EvidenceReviewError, review_knowledge_bundle


def _bundle(path):
    data = {
        "schema_version": 1,
        "sources": [
            {"source_id": "s1", "dataset_name": "Primary notes", "split": "knowledge", "rights_review_status": "requires_human_review"},
            {"source_id": "s2", "dataset_name": "Second notes", "split": "knowledge", "rights_review_status": "requires_human_review"},
        ],
        "segments": [
            {"segment_id": "p1", "source_id": "s1", "text": "Water contains hydrogen and oxygen molecules."},
            {"segment_id": "p2", "source_id": "s2", "text": "Water contains hydrogen and oxygen molecules in ordinary conditions."},
            {"segment_id": "p3", "source_id": "s2", "text": "Water does not contain hydrogen and oxygen molecules in ordinary conditions."},
        ],
        "candidate_claims": [
            {"claim_id": "c1", "source_id": "s1", "segment_id": "p1", "text": "Water contains hydrogen and oxygen molecules."},
            {"claim_id": "c2", "source_id": "s1", "segment_id": "p1", "text": "A completely unrelated sentence about astronomy."},
        ],
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def test_links_candidate_evidence_and_keeps_claim_unverified(tmp_path):
    source = tmp_path / "bundle.json"
    output = tmp_path / "review.json"
    _bundle(source)

    result = review_knowledge_bundle(source, output, minimum_overlap=0.3)

    claim = result["reviewed_claims"][0]
    assert claim["evidence_candidates"]
    assert all(item["source_id"] == "s2" for item in claim["evidence_candidates"])
    assert claim["verification_status"] == "unverified"
    assert result["summary"]["all_claims_unverified"] is True
    assert json.loads(output.read_text(encoding="utf-8"))["schema_version"] == 1


def test_no_matching_evidence_is_reported_without_claiming_disproof(tmp_path):
    source = tmp_path / "bundle.json"
    _bundle(source)

    result = review_knowledge_bundle(source, tmp_path / "review.json")

    claim = result["reviewed_claims"][1]
    assert claim["review_status"] == "no_matching_evidence_found"
    assert claim["verification_status"] == "unverified"


def test_flags_simple_negation_mismatch_only_as_possible_conflict(tmp_path):
    source = tmp_path / "bundle.json"
    _bundle(source)

    result = review_knowledge_bundle(source, tmp_path / "review.json", minimum_overlap=0.3)

    claim = result["reviewed_claims"][0]
    assert any(x["heuristic_relation"] == "possible_conflict_signal" for x in claim["evidence_candidates"])


def test_rejects_invalid_thresholds_and_malformed_bundle(tmp_path):
    source = tmp_path / "bundle.json"
    source.write_text('{"schema_version": 2}', encoding="utf-8")
    with pytest.raises(EvidenceReviewError, match="Unsupported"):
        review_knowledge_bundle(source, tmp_path / "review.json")
    with pytest.raises(EvidenceReviewError, match="minimum_overlap"):
        review_knowledge_bundle(source, tmp_path / "review.json", minimum_overlap=0)


def test_evidence_candidates_include_tfidf_similarity_and_remain_unverified(tmp_path):
    source = tmp_path / "bundle.json"
    _bundle(source)

    result = review_knowledge_bundle(source, tmp_path / "review.json", minimum_overlap=0.3)

    candidates = result["reviewed_claims"][0]["evidence_candidates"]
    assert candidates
    assert all(0.0 <= item["tfidf_cosine_similarity"] <= 1.0 for item in candidates)
    assert result["method"]["name"] == "token_overlap_and_tfidf_cosine"
    assert "not embedding-based" in result["method"]["similarity_note"]
    assert result["reviewed_claims"][0]["verification_status"] == "unverified"


def test_tfidf_helper_returns_normalised_sparse_vectors():
    from aurora.evidence_review import _cosine, _tfidf_vectors

    vectors = _tfidf_vectors([
        {"water", "hydrogen", "oxygen"},
        {"water", "hydrogen", "oxygen", "chemistry"},
        {"astronomy", "planet", "telescope"},
    ])

    assert 0.0 < _cosine(vectors[0], vectors[1]) <= 1.0
    assert _cosine(vectors[0], vectors[2]) == 0.0
