import json

from aurora.config import ModelConfig
from scripts.audit_foundation import audit


def test_audit_reports_parameter_scale_and_does_not_claim_capability(tmp_path):
    references = tmp_path / "references.json"
    references.write_text(json.dumps({
        "references": [{
            "name": "Reference-70M",
            "model_id": "org/reference-70m",
            "parameters": 70000000,
            "model_card": "https://example.org/model-card"
        }],
        "evaluation_policy": {"same_held_out_corpus_required_for_loss_comparison": True}
    }), encoding="utf-8")
    report = audit(
        config=ModelConfig(block_size=8, d_model=8, n_heads=2, n_layers=1),
        references_path=references
    )
    assert report["status"] == "passed_engineering_integrity_checks"
    assert report["model"]["forward_pass_finite"] is True
    assert report["model"]["checkpoint_loaded"] is False
    assert report["published_reference_models"][0]["published_parameters"] == 70000000
    assert report["strength_assessment"]["verdict"].startswith("not_established")
    assert report["held_out_evaluation"]["status"] == "not_run"


def test_audit_measures_independent_byte_heldout_loss(tmp_path):
    references = tmp_path / "references.json"
    references.write_text(json.dumps({"references": [], "evaluation_policy": {}}), encoding="utf-8")
    evaluation = tmp_path / "heldout.txt"
    evaluation.write_text("A held out evaluation sample for AURORA.", encoding="utf-8")
    report = audit(
        config=ModelConfig(block_size=8, d_model=8, n_heads=2, n_layers=1),
        references_path=references,
        evaluation_text=evaluation
    )
    metrics = report["held_out_evaluation"]
    assert metrics["status"] == "measured"
    assert metrics["target_bytes"] > 0
    assert metrics["bits_per_byte"] > 0
    assert metrics["uniform_byte_baseline_bits_per_byte"] == 8.0
