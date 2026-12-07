import json
import pytest
from aurora.mixture_experiments import MixtureExperimentError, build_mixture_experiments

def test_builds_reproducible_global_mixture_plans_and_preserves_eval_weights(tmp_path):
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps({
        "schema_version": 1, "dataset_fingerprint": "dataset-fingerprint",
        "tokenizer_sha256": "tokenizer-hash",
        "samples": [
            {"sample_id": "en-1", "split": "train", "language": "en", "source_id": "s1", "subject": "math"},
            {"sample_id": "en-2", "split": "train", "language": "en", "source_id": "s1", "subject": "math"},
            {"sample_id": "yo-1", "split": "train", "language": "yo", "source_id": "s2", "subject": "biology"},
            {"sample_id": "val", "split": "validation", "language": "yo", "source_id": "s2"},
            {"sample_id": "test", "split": "test", "language": "en", "source_id": "s1"},
        ],
    }), encoding="utf-8")
    first = build_mixture_experiments(manifest_path=source, output_dir=tmp_path / "out-a", seed=7)
    second = build_mixture_experiments(manifest_path=source, output_dir=tmp_path / "out-b", seed=7)
    assert first["status"] == "plans_created_not_executed"
    ids1 = [x["experiment_id"] for x in first["experiments"] if x["status"] == "planned"]
    ids2 = [x["experiment_id"] for x in second["experiments"] if x["status"] == "planned"]
    assert ids1 == ids2
    language = json.loads((tmp_path / "out-a/language_balanced/dataset-manifest.json").read_text())
    by_id = {row["sample_id"]: row for row in language["samples"]}
    assert by_id["en-1"]["sampling_weight"] == pytest.approx(by_id["en-2"]["sampling_weight"])
    assert by_id["yo-1"]["sampling_weight"] > by_id["en-1"]["sampling_weight"]
    assert by_id["val"]["sampling_weight"] == 1.0
    assert by_id["test"]["sampling_weight"] == 1.0
    assert next(x for x in first["experiments"] if x["strategy"] == "subject_balanced")["status"] == "planned"

def test_subject_balancing_is_skipped_without_subject_metadata(tmp_path):
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps({"samples": [
        {"sample_id": "a", "split": "train", "source_id": "a"},
        {"sample_id": "b", "split": "train", "source_id": "b"},
    ]}), encoding="utf-8")
    plan = build_mixture_experiments(manifest_path=source, output_dir=tmp_path / "out")
    subject = next(x for x in plan["experiments"] if x["strategy"] == "subject_balanced")
    assert subject["status"] == "skipped"

def test_rejects_duplicate_sample_ids(tmp_path):
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps({"samples": [
        {"sample_id": "dup", "split": "train"},
        {"sample_id": "dup", "split": "validation"},
    ]}), encoding="utf-8")
    with pytest.raises(MixtureExperimentError, match="duplicate"):
        build_mixture_experiments(manifest_path=source, output_dir=tmp_path / "out")

def test_balanced_weights_obey_hard_cap_and_mean_one(tmp_path):
    source = tmp_path / "manifest.json"
    rows = [{"sample_id": f"common-{i}", "split": "train", "language": "en"}
            for i in range(20)]
    rows.append({"sample_id": "rare", "split": "train", "language": "yo"})
    source.write_text(json.dumps({"samples": rows}), encoding="utf-8")
    build_mixture_experiments(manifest_path=source, output_dir=tmp_path / "out",
                              max_weight=1.5)
    variant = json.loads((tmp_path / "out/language_balanced/dataset-manifest.json").read_text())
    weights = [row["sampling_weight"] for row in variant["samples"]]
    assert max(weights) <= 1.5 + 1e-9
    assert sum(weights) / len(weights) == pytest.approx(1.0, abs=1e-9)
