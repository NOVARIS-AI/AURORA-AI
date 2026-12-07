import json
from pathlib import Path

from scripts.preflight_modern_pretraining import preflight


def test_preflight_blocks_missing_inputs_and_unapproved_candidate(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "status": "architecture_candidate_not_pretrained",
        "model": {"vocab_size": 32000, "block_size": 4096},
        "promotion": {"training_authorized": False},
    }))
    report = preflight(
        config_path=config,
        tokenizer_model_path=tmp_path / "missing.model",
        manifest_path=tmp_path / "missing-manifest.json",
        corpus_root=tmp_path / "missing-corpus",
        rights_report_path=tmp_path / "missing-rights.json",
        device_name="cpu",
    )
    assert report["status"] == "blocked"
    assert report["training_started"] is False
    assert report["weights_updated"] is False
    names = {item["check"] for item in report["blockers"]}
    assert "model_training_authorization" in names
    assert "tokenizer_model" in names
    assert "training_manifest" in names
    assert "exact_sample_rights" in names
