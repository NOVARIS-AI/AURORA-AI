import json

from scripts.audit_modern_transformer import audit_modern_transformer


def test_modern_transformer_audit_checks_instantiated_parameter_count(tmp_path):
    config = {
        "schema_version": 1,
        "model": {
            "vocab_size": 128, "block_size": 16, "d_model": 32,
            "n_layers": 2, "n_heads": 4, "n_kv_heads": 2,
            "ffn_hidden_size": 64, "dropout": 0.0, "rope_theta": 10000.0,
            "tokenizer": "test-byte-v1", "target_parameters": 1,
            "max_parameters": 100000,
        },
    }
    path = tmp_path / "modern.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    report = audit_modern_transformer(path, smoke_sequence_length=4)
    assert report["parameter_estimate_matches"] is True
    assert report["within_parameter_budget"] is True
    assert report["logits_shape"] == [1, 4, 128]
    assert report["training_started"] is False
    assert report["weights_updated"] is False
