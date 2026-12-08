import hashlib
import json
from pathlib import Path

import pytest
import torch

from aurora.text_pretraining import ByteStream, TextPretrainingError, _batch, load_corpus, train_text_model
from aurora.text_corpus_preflight import validate_text_corpus


def make_corpus(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    clearances = []
    # Each source belongs to exactly one split; every sample has enough bytes
    # for a short test context and is deliberately authored fixture text.
    for split, source, sample_id in [
        ("train", "source-train", "train-1"),
        ("validation", "source-validation", "validation-1"),
        ("test", "source-test", "test-1"),
    ]:
        rel = f"{sample_id}.txt"
        raw = (f"{sample_id} independent fixture corpus text " * 8).encode("utf-8")
        (root / rel).write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        rows.append({
            "sample_id": sample_id, "source_id": source, "path": rel,
            "content_sha256": digest, "split": split,
            "content_origin": "externally_authored", "chatgpt_generated": False,
            "training_use": "model_training",
        })
        clearances.append({
            "sample_id": sample_id, "source_id": source, "content_sha256": digest,
            "status": "approved_for_model_training", "scope": "model_training",
            "permission_basis": "test fixture permission", "rights_holder_or_authority": "fixture author",
            "license_or_permission_reference": "fixture licence", "reviewed_by": "fixture reviewer",
            "reviewed_at": "2026-12-06T00:00:00Z", "evidence_urls": ["https://example.org/fixture"],
        })
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": 1, "purpose": "aurora_text_model_training",
        "corpus_status": "rights_cleared_candidate_corpus", "samples": rows,
    }), encoding="utf-8")
    rights = root / "rights.json"
    rights.write_text(json.dumps({
        "schema_version": 1, "purpose": "aurora_model_training", "clearances": clearances,
    }), encoding="utf-8")
    return manifest, rights


def test_load_corpus_verifies_hashes_and_source_isolated_splits(tmp_path):
    manifest, _ = make_corpus(tmp_path)
    samples, streams = load_corpus(manifest, tmp_path)
    assert len(samples) == 3
    assert all(streams[s].numel > 2 for s in ("train", "validation", "test"))


def test_load_corpus_blocks_changed_bytes(tmp_path):
    manifest, _ = make_corpus(tmp_path)
    (tmp_path / "train-1.txt").write_text("tampered bytes", encoding="utf-8")
    with pytest.raises(TextPretrainingError, match="SHA-256 mismatch"):
        load_corpus(manifest, tmp_path)


def test_load_corpus_blocks_source_leakage(tmp_path):
    manifest, _ = make_corpus(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["samples"][1]["source_id"] = "source-train"
    manifest.write_text(json.dumps(payload))
    with pytest.raises(TextPretrainingError, match="Source leakage"):
        load_corpus(manifest, tmp_path)


def test_load_corpus_blocks_chatgpt_generated_material(tmp_path):
    manifest, _ = make_corpus(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["samples"][0]["chatgpt_generated"] = True
    manifest.write_text(json.dumps(payload))
    with pytest.raises(TextPretrainingError, match="externally authored"):
        load_corpus(manifest, tmp_path)


def test_training_updates_weights_and_saves_checkpoint_with_rights_gate(tmp_path):
    manifest, rights = make_corpus(tmp_path / "corpus")
    config = tmp_path / "tiny-config.json"
    config.write_text(json.dumps({
        "model": {
            "vocab_size": 256, "block_size": 8, "d_model": 16, "n_heads": 2,
            "n_layers": 1, "ff_multiplier": 2, "dropout": 0.0,
            "tokenizer": "byte-v1", "target_parameters": 1, "max_parameters": 100000,
            "gradient_checkpointing": True,
        },
        "training": {"seed": 3},
    }))
    report = train_text_model(
        config_path=config, manifest_path=manifest, corpus_root=tmp_path / "corpus",
        rights_report_path=rights, output_dir=tmp_path / "run",
        max_steps=2, eval_interval=1, eval_batches=1, batch_size=1,
        block_size=8, gradient_accumulation=1, learning_rate=1e-3,
        min_learning_rate=1e-4, warmup_steps=1, device_name="cpu",
        allow_small_corpus_experiment=True,
    )
    assert report["status"] == "completed"
    assert report["parameters"] > 0
    assert report["rights_gate"]["legal_clearance_certified"] is False
    assert (tmp_path / "run" / "aurora-70m-best.pt").is_file()
    assert (tmp_path / "run" / "training-report.json").is_file()



def test_small_corpus_blocks_training_unless_explicit_smoke_test(tmp_path):
    manifest, rights = make_corpus(tmp_path / "corpus")
    config = tmp_path / "tiny-config.json"
    config.write_text(json.dumps({
        "model": {
            "vocab_size": 256, "block_size": 8, "d_model": 16, "n_heads": 2,
            "n_layers": 1, "ff_multiplier": 2, "dropout": 0.0,
            "tokenizer": "byte-v1", "target_parameters": 1, "max_parameters": 100000,
            "gradient_checkpointing": False,
        },
        "training": {},
    }))
    with pytest.raises(TextPretrainingError, match="too small for meaningful 70M pretraining"):
        train_text_model(
            config_path=config, manifest_path=manifest, corpus_root=tmp_path / "corpus",
            rights_report_path=rights, output_dir=tmp_path / "blocked-run",
            max_steps=2, eval_interval=1, eval_batches=1, batch_size=1,
            block_size=8, gradient_accumulation=1, device_name="cpu",
        )
    with pytest.raises(TextPretrainingError, match="limited to 20 optimizer steps"):
        train_text_model(
            config_path=config, manifest_path=manifest, corpus_root=tmp_path / "corpus",
            rights_report_path=rights, output_dir=tmp_path / "blocked-long-run",
            max_steps=21, eval_interval=1, eval_batches=1, batch_size=1,
            block_size=8, gradient_accumulation=1, device_name="cpu",
            allow_small_corpus_experiment=True,
        )

def test_training_fails_closed_without_rights_report(tmp_path):
    manifest, _ = make_corpus(tmp_path / "corpus")
    config = tmp_path / "tiny-config.json"
    config.write_text(json.dumps({
        "model": {
            "vocab_size": 256, "block_size": 8, "d_model": 16, "n_heads": 2,
            "n_layers": 1, "ff_multiplier": 2, "dropout": 0.0,
            "tokenizer": "byte-v1", "target_parameters": 1, "max_parameters": 100000,
            "gradient_checkpointing": False,
        },
        "training": {},
    }))
    with pytest.raises(ValueError, match="Cannot read training rights report"):
        train_text_model(
            config_path=config, manifest_path=manifest, corpus_root=tmp_path / "corpus",
            rights_report_path=tmp_path / "missing-rights.json", output_dir=tmp_path / "run",
            max_steps=1, eval_interval=1, eval_batches=1, batch_size=1,
            block_size=8, gradient_accumulation=1, device_name="cpu",
        )


def test_training_resumes_from_latest_checkpoint(tmp_path):
    manifest, rights = make_corpus(tmp_path / "corpus")
    config = tmp_path / "tiny-config.json"
    config.write_text(json.dumps({
        "model": {
            "vocab_size": 256, "block_size": 8, "d_model": 16, "n_heads": 2,
            "n_layers": 1, "ff_multiplier": 2, "dropout": 0.0,
            "tokenizer": "byte-v1", "target_parameters": 1, "max_parameters": 100000,
            "gradient_checkpointing": False,
        },
        "training": {"seed": 7},
    }))
    output = tmp_path / "resumable-run"
    first = train_text_model(
        config_path=config, manifest_path=manifest, corpus_root=tmp_path / "corpus",
        rights_report_path=rights, output_dir=output, max_steps=1, eval_interval=1,
        eval_batches=1, batch_size=1, block_size=8, gradient_accumulation=1,
        learning_rate=1e-3, min_learning_rate=1e-4, warmup_steps=1, device_name="cpu",
        allow_small_corpus_experiment=True,
    )
    assert first["status"] == "completed"
    resumed = train_text_model(
        config_path=config, manifest_path=manifest, corpus_root=tmp_path / "corpus",
        rights_report_path=rights, output_dir=output, max_steps=2, eval_interval=1,
        eval_batches=1, batch_size=1, block_size=8, gradient_accumulation=1,
        learning_rate=1e-3, min_learning_rate=1e-4, warmup_steps=1,
        device_name="cpu", resume_from=output / "aurora-70m-latest.pt",
        allow_small_corpus_experiment=True,
    )
    assert resumed["resumed_from_step"] == 1
    assert resumed["steps"] == 2



def test_corpus_streams_are_disk_backed_and_keep_documents_separate(tmp_path):
    manifest, _ = make_corpus(tmp_path)
    _, streams = load_corpus(manifest, tmp_path)
    train = streams["train"]
    assert isinstance(train, ByteStream)
    assert len(train.chunks) == 1
    assert train.chunks[0].dtype == torch.uint8
    x, y = _batch(train, batch_size=2, block_size=8, device=torch.device("cpu"))
    assert x.shape == (2, 8)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_preflight_validates_corpus_without_training_or_weight_updates(tmp_path):
    manifest, rights = make_corpus(tmp_path / "corpus")
    report = validate_text_corpus(
        manifest_path=manifest, corpus_root=tmp_path / "corpus", rights_report_path=rights
    )
    assert report["status"] == "preflight_passed"
    assert report["training_started"] is False
    assert report["weights_updated"] is False
    assert report["sample_count"] == 3
    assert report["legal_clearance_certified"] is False


def test_corpus_preflight_imports_without_pytorch(tmp_path):
    import subprocess
    import sys

    manifest, rights = make_corpus(tmp_path / "corpus")
    code = (
        "import sys; sys.modules['torch'] = None; "
        "from aurora.text_corpus_preflight import validate_text_corpus; "
        "r = validate_text_corpus(manifest_path=sys.argv[1], corpus_root=sys.argv[2], rights_report_path=sys.argv[3]); "
        "assert r['status'] == 'preflight_passed'; print(r['sample_count'])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(manifest), str(tmp_path / "corpus"), str(rights)],
        capture_output=True, text=True, check=True,
    )
    assert result.stdout.strip() == "3"



def test_load_corpus_preserves_positive_sampling_weights(tmp_path):
    manifest, _ = make_corpus(tmp_path)
    payload = json.loads(manifest.read_text())
    for index, row in enumerate(payload["samples"]):
        row["sampling_weight"] = float(index + 1)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    samples, streams = load_corpus(manifest, tmp_path)
    assert [sample.sampling_weight for sample in samples] == [1.0, 2.0, 3.0]
    assert streams["train"].weights == [1.0]


def test_load_corpus_rejects_invalid_sampling_weights(tmp_path):
    manifest, _ = make_corpus(tmp_path)
    payload = json.loads(manifest.read_text())
    payload["samples"][0]["sampling_weight"] = 0
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(TextPretrainingError, match="invalid positive sampling_weight"):
        load_corpus(manifest, tmp_path)


def test_weighted_batch_sampling_respects_document_weights(tmp_path):
    first = torch.arange(32, dtype=torch.uint8)
    second = torch.arange(32, dtype=torch.uint8)
    stream = ByteStream([first, second], [1.0, 100.0])
    import random
    random.seed(123)
    x, _ = _batch(stream, batch_size=200, block_size=4, device=torch.device("cpu"))
    # The second document uses the same byte values, so inspect sampled windows
    # through a deterministic spy on random.choices instead of tensor contents.
    calls = []
    original = random.choices
    def spy(population, weights, k):
        calls.append((list(population), list(weights), k))
        return [population[-1]] * k
    random.choices = spy
    try:
        _batch(stream, batch_size=3, block_size=4, device=torch.device("cpu"))
    finally:
        random.choices = original
    assert calls == [([0, 1], [1.0, 100.0], 3)]



def test_evaluation_batch_sampling_ignores_training_weights(monkeypatch):
    import random
    stream = ByteStream([
        torch.arange(32, dtype=torch.uint8),
        torch.arange(32, dtype=torch.uint8),
    ], [1.0, 100.0])
    def forbidden(*args, **kwargs):
        raise AssertionError("evaluation must not use weighted document sampling")
    monkeypatch.setattr(random, "choices", forbidden)
    x, y = _batch(
        stream, batch_size=2, block_size=4, device=torch.device("cpu"),
        use_weights=False,
    )
    assert x.shape == y.shape == (2, 4)



def test_load_corpus_uses_sentencepiece_token_ids_without_byte_mapping(tmp_path):
    class FakeTokenizer:
        name = "sentencepiece-v1"
        vocab_size = 512
        def encode(self, text):
            return [300, 301, 302, 303]
    corpus = tmp_path / "corpus"
    manifest, _ = make_corpus(corpus)
    _, streams = load_corpus(manifest, corpus, tokenizer=FakeTokenizer())
    assert streams["train"].chunks[0].dtype == torch.long
    assert streams["train"].chunks[0].tolist() == [300, 301, 302, 303]
