import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from aurora import training_data_pipeline as pipeline


class FakeTokenizer:
    def __init__(self, model_file):
        self.model_file = model_file

    def encode(self, text, out_type=int):
        return [ord(char) % 100 for char in text]


def _fixture(tmp_path, monkeypatch, texts=None):
    texts = texts or ["first independent text " * 8, "second independent text " * 8, "third independent text " * 8]
    root = tmp_path / "source"
    root.mkdir()
    samples = []
    rows = []
    for i, text in enumerate(texts):
        path = root / f"doc-{i}.txt"
        raw = text.encode()
        path.write_bytes(raw)
        samples.append(SimpleNamespace(
            sample_id=f"sample-{i}", source_id=f"source-{i}",
            content_sha256=hashlib.sha256(raw).hexdigest(), path=path,
            split=("train", "validation", "test")[i % 3],
        ))
        rows.append({
            "sample_id": f"sample-{i}", "source_id": f"source-{i}",
            "content_sha256": hashlib.sha256(raw).hexdigest(),
            "path": path.name, "split": ("train", "validation", "test")[i % 3],
            "content_origin": "externally_authored", "chatgpt_generated": False,
            "training_use": "model_training", "language": ("en", "sw", "yo")[i % 3],
            "source": f"provider-{i}",
        })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": 1, "purpose": "aurora_text_model_training",
        "corpus_status": "rights_cleared_candidate_corpus", "samples": rows,
    }))
    rights = tmp_path / "rights.json"
    rights.write_text(json.dumps({
        "schema_version": 1, "purpose": "aurora_model_training",
        "clearances": [
            {"sample_id": sample.sample_id, "source_id": sample.source_id,
             "content_sha256": sample.content_sha256, "status": "approved_for_model_training",
             "scope": "model_training"}
            for sample in samples
        ],
    }))
    tokenizer_model = tmp_path / "tokenizer.model"
    tokenizer_model.write_bytes(b"fake-model")
    monkeypatch.setattr(pipeline, "load_corpus", lambda *_: (samples, {}))
    monkeypatch.setattr(pipeline, "verify_training_rights", lambda *_: {"status": "verified_fixture"})
    monkeypatch.setitem(sys.modules, "sentencepiece", types.SimpleNamespace(SentencePieceProcessor=FakeTokenizer))
    return root, manifest, rights, tokenizer_model, samples


def test_pipeline_preserves_source_splits_and_emits_tokenized_manifest(tmp_path, monkeypatch):
    root, manifest, rights, tokenizer, samples = _fixture(tmp_path, monkeypatch)
    output = tmp_path / "prepared"
    report = pipeline.prepare_foundation_dataset(
        manifest_path=manifest, corpus_root=root, rights_report_path=rights,
        tokenizer_model_path=tokenizer, output_dir=output,
    )
    payload = json.loads((output / "dataset-manifest.json").read_text())
    assert report["prepared_samples"] == 3
    assert report["language_document_counts"] == {"en": 1, "sw": 1, "yo": 1}
    assert sum(report["simulated_language_sampling_share"].values()) == pytest.approx(1.0)
    assert (output / "mixture-simulation.json").is_file()
    assert {row["split"] for row in payload["samples"]} == {"train", "validation", "test"}
    assert all(row["token_count"] > 0 for row in payload["samples"])
    assert all((output / row["path"]).is_file() for row in payload["samples"])
    scoped_rights = json.loads((output / "training-rights-receipt.json").read_text())
    assert {item["sample_id"] for item in scoped_rights["clearances"]} == {row["sample_id"] for row in payload["samples"]}
    assert "No new rights approval" in scoped_rights["derivation_note"]
    assert report["training_started"] is False


def test_pipeline_fingerprint_is_deterministic(tmp_path, monkeypatch):
    root, manifest, rights, tokenizer, _ = _fixture(tmp_path, monkeypatch)
    first = pipeline.prepare_foundation_dataset(
        manifest_path=manifest, corpus_root=root, rights_report_path=rights,
        tokenizer_model_path=tokenizer, output_dir=tmp_path / "out-a",
    )
    second = pipeline.prepare_foundation_dataset(
        manifest_path=manifest, corpus_root=root, rights_report_path=rights,
        tokenizer_model_path=tokenizer, output_dir=tmp_path / "out-b",
    )
    assert first["dataset_fingerprint"] == second["dataset_fingerprint"]


def test_pipeline_keeps_near_duplicates_and_flags_them(tmp_path, monkeypatch):
    repeated = "the same words appear in this document many times " * 12
    texts = [repeated, repeated + " extra", "an unrelated document " * 20]
    root, manifest, rights, tokenizer, _ = _fixture(tmp_path, monkeypatch, texts)
    monkeypatch.setattr(
        pipeline, "_simhash",
        lambda text: 0 if text.startswith("the same words") else (1 << 64) - 1,
    )
    report = pipeline.prepare_foundation_dataset(
        manifest_path=manifest, corpus_root=root, rights_report_path=rights,
        tokenizer_model_path=tokenizer, output_dir=tmp_path / "prepared",
        near_duplicate_distance=3,
    )
    assert report["prepared_samples"] == 3
    assert report["near_duplicate_flags"] >= 1


def test_pipeline_blocks_evaluation_contamination(tmp_path, monkeypatch):
    root, manifest, rights, tokenizer, samples = _fixture(tmp_path, monkeypatch)
    fingerprints = tmp_path / "eval.json"
    fingerprints.write_text(json.dumps({"sha256": [samples[0].content_sha256]}))
    output = tmp_path / "prepared"
    with pytest.raises(pipeline.DataPipelineError, match="Evaluation contamination"):
        pipeline.prepare_foundation_dataset(
            manifest_path=manifest, corpus_root=root, rights_report_path=rights,
            tokenizer_model_path=tokenizer, output_dir=output,
            evaluation_fingerprints_path=fingerprints,
        )
    assert json.loads((output / "contamination-report.json").read_text())


def test_pipeline_rejects_invalid_mixture_weights(tmp_path, monkeypatch):
    root, manifest, rights, tokenizer, _ = _fixture(tmp_path, monkeypatch)
    mixture = tmp_path / "mixture.json"
    mixture.write_text(json.dumps({"language_weights": {"en": 0}, "source_weights": {}}))
    with pytest.raises(pipeline.DataPipelineError, match="positive weight"):
        pipeline.prepare_foundation_dataset(
            manifest_path=manifest, corpus_root=root, rights_report_path=rights,
            tokenizer_model_path=tokenizer, output_dir=tmp_path / "prepared",
            mixture_config_path=mixture,
        )


def test_simhash_is_deterministic_and_distance_is_symmetric():
    left = pipeline._simhash("A sample sentence for deterministic hashing.")
    right = pipeline._simhash("A sample sentence for deterministic hashing.")
    other = pipeline._simhash("An entirely different collection of words.")
    assert left == right
    assert pipeline._distance(left, other) == pipeline._distance(other, left)


def test_pipeline_blocks_exact_duplicates_crossing_splits(tmp_path, monkeypatch):
    repeated = "the same exact source content repeated " * 20
    root, manifest, rights, tokenizer, samples = _fixture(
        tmp_path, monkeypatch, [repeated, repeated, "separate validation text " * 20]
    )
    # Move the duplicate sample into a different split to model leakage.
    samples[1].split = "validation"
    with pytest.raises(pipeline.DataPipelineError, match="contamination"):
        pipeline.prepare_foundation_dataset(
            manifest_path=manifest, corpus_root=root, rights_report_path=rights,
            tokenizer_model_path=tokenizer, output_dir=tmp_path / "prepared",
        )



def test_pipeline_combines_lane_modality_language_and_source_weights(tmp_path, monkeypatch):
    root, manifest, rights, tokenizer, _ = _fixture(tmp_path, monkeypatch)
    payload = json.loads(manifest.read_text())
    for index, row in enumerate(payload["samples"]):
        row["lane"] = "text_language" if index < 2 else "mathematics"
        row["modality"] = "text"
    manifest.write_text(json.dumps(payload))
    mixture = tmp_path / "mixture.json"
    mixture.write_text(json.dumps({
        "schema_version": 1,
        "lane_weights": {"mathematics": 2.0},
        "modality_weights": {"text": 1.5},
        "language_weights": {"yo": 3.0},
        "source_weights": {"provider-0": 2.0},
    }))
    output = tmp_path / "prepared"
    report = pipeline.prepare_foundation_dataset(
        manifest_path=manifest, corpus_root=root, rights_report_path=rights,
        tokenizer_model_path=tokenizer, output_dir=output,
        mixture_config_path=mixture,
    )
    prepared = json.loads((output / "dataset-manifest.json").read_text())["samples"]
    weights = {row["sample_id"]: row["sampling_weight"] for row in prepared}
    assert weights["sample-0"] == pytest.approx(3.0)
    assert weights["sample-1"] == pytest.approx(1.5)
    assert weights["sample-2"] == pytest.approx(9.0)
    assert report["weighted_sampling_enabled"] is True
    assert report["weight_dimensions"] == ["lane", "modality", "language", "source"]



def test_pipeline_auto_balances_underrepresented_lanes(tmp_path, monkeypatch):
    root, manifest, rights, tokenizer, _ = _fixture(tmp_path, monkeypatch)
    payload = json.loads(manifest.read_text())
    for index, row in enumerate(payload["samples"]):
        row["lane"] = "text_language" if index < 2 else "mathematics"
        row["modality"] = "text"
    manifest.write_text(json.dumps(payload))
    mixture = tmp_path / "mixture.json"
    mixture.write_text(json.dumps({
        "schema_version": 1,
        "auto_balance": ["lane"],
        "balance_power": 0.5,
    }))
    output = tmp_path / "prepared"
    pipeline.prepare_foundation_dataset(
        manifest_path=manifest, corpus_root=root, rights_report_path=rights,
        tokenizer_model_path=tokenizer, output_dir=output,
        mixture_config_path=mixture,
    )
    prepared = json.loads((output / "dataset-manifest.json").read_text())["samples"]
    weights = {row["sample_id"]: row["sampling_weight"] for row in prepared}
    assert weights["sample-0"] == pytest.approx(1.0)
    assert weights["sample-1"] == pytest.approx(1.0)
    assert weights["sample-2"] == pytest.approx(2 ** 0.5)
