import json

import pytest

from aurora.config import ModelConfig, load_training_config


def test_model_config_rejects_incompatible_dimensions():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=30, n_heads=4)


def test_training_config_loads_known_values(tmp_path):
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps({"d_model": 64, "n_heads": 4, "seed": 9}))
    assert load_training_config(path) == {"d_model": 64, "n_heads": 4, "seed": 9}


def test_training_config_rejects_unknown_keys(tmp_path):
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps({"n_head": 4}))
    with pytest.raises(ValueError, match="Unknown"):
        load_training_config(path)


def test_training_config_requires_json_object(tmp_path):
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(ValueError, match="JSON object"):
        load_training_config(path)
