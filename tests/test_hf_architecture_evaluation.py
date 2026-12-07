import json
import pytest
from aurora.hf_architecture_evaluation import ArchitectureEvaluationError,build_architecture_evaluation,compare_architecture

TARGET={"hidden_size":512,"num_hidden_layers":18,"num_attention_heads":8,"num_key_value_heads":2,"vocab_size":32000,"max_position_embeddings":4096}

def test_exact_structural_metadata_is_compared_without_claiming_quality():
    candidate={"architecture_metadata":{"hidden_size":512,"num_hidden_layers":18,"num_attention_heads":8,"num_key_value_heads":2,"vocab_size":32000,"max_position_embeddings":4096}}
    result=compare_architecture(candidate,TARGET)
    assert result["status"]=="partial_structural_alignment"
    assert result["matched_fields"]==6 and result["mismatched_fields"]==0
    assert "not a benchmark" in result["interpretation"]

def test_unknown_architecture_fields_are_not_guessed():
    result=compare_architecture({"architecture_metadata":{}},TARGET)
    assert result["status"]=="insufficient_metadata" and result["known_fields"]==0
    assert result["unknown_fields"]==list(TARGET)

def test_structural_differences_are_reported():
    result=compare_architecture({"architecture_metadata":{"hidden_size":768,"num_hidden_layers":24}},TARGET)
    assert result["status"]=="structural_differences_found" and result["mismatched_fields"]==2

def test_report_never_adopts_or_authorizes_candidates(tmp_path):
    discovery=tmp_path/"discovery.json"
    discovery.write_text(json.dumps({"candidates":[{"repo_id":"org/model","revision":"d"*40,
        "repository_url":"https://huggingface.co/org/model","lane":"text_language",
        "architecture_metadata":{"hidden_size":512},"license_claim":"apache-2.0"}]}),encoding="utf-8")
    target=tmp_path/"target.json"
    target.write_text(json.dumps({"target_id":"test","architecture":TARGET}),encoding="utf-8")
    report=build_architecture_evaluation(discovery,target)
    assert report["candidate_count"]==1
    assert report["evaluations"][0]["adopted_by_aurora"] is False
    assert report["evaluations"][0]["training_eligible"] is False
    assert report["execution_and_approval"]["checkpoint_files_downloaded"] is False
    assert report["execution_and_approval"]["training_authorized"] is False

def test_malformed_discovery_report_is_rejected(tmp_path):
    discovery=tmp_path/"discovery.json"; discovery.write_text("[]",encoding="utf-8")
    target=tmp_path/"target.json"; target.write_text(json.dumps({"architecture":TARGET}),encoding="utf-8")
    with pytest.raises(ArchitectureEvaluationError): build_architecture_evaluation(discovery,target)
