import torch
import pytest

from aurora.text_pretraining import TextSample
from aurora.unified_training import (
    TokenStream, UnifiedTrainingError, encode_samples, learning_rate_at_step,
    sample_token_batch,
)


class FakeSentencePiece:
    def encode(self, text, out_type=int):
        assert out_type is int
        return [ord(char) % 64 for char in text]


def test_encode_samples_keeps_documents_in_separate_split_chunks(tmp_path):
    train = tmp_path / "train.txt"
    valid = tmp_path / "valid.txt"
    test = tmp_path / "test.txt"
    train.write_text("training document", encoding="utf-8")
    valid.write_text("validation document", encoding="utf-8")
    test.write_text("test document", encoding="utf-8")
    samples = [
        TextSample("tr", "src-tr", "unused", train, "train"),
        TextSample("va", "src-va", "unused", valid, "validation"),
        TextSample("te", "src-te", "unused", test, "test"),
    ]
    streams = encode_samples(samples, FakeSentencePiece())
    assert len(streams["train"].chunks) == 1
    assert len(streams["validation"].chunks) == 1
    assert len(streams["test"].chunks) == 1
    assert streams["train"].chunks[0].numel() == len("training document")


def test_encode_samples_rejects_invalid_tokenizer_output(tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("hello", encoding="utf-8")

    class InvalidTokenizer:
        def encode(self, text, out_type=int):
            return [1, -1]

    sample = TextSample("id", "source", "unused", source, "train")
    with pytest.raises(UnifiedTrainingError, match="invalid token IDs"):
        encode_samples([sample], InvalidTokenizer())


def test_batch_sampler_respects_document_boundaries_and_shift():
    stream = TokenStream([torch.arange(20), torch.arange(30, 50)])
    generator = torch.Generator(device="cpu").manual_seed(7)
    inputs, targets = sample_token_batch(
        stream, batch_size=4, block_size=6, device=torch.device("cpu"),
        generator=generator,
    )
    assert inputs.shape == targets.shape == (4, 6)
    torch.testing.assert_close(targets, inputs + 1)
    assert all(torch.all(row < 20) or torch.all(row >= 30) for row in inputs)


def test_batch_sampler_rejects_documents_shorter_than_context():
    with pytest.raises(UnifiedTrainingError, match="Longest tokenized document"):
        sample_token_batch(
            TokenStream([torch.arange(5)]), batch_size=1, block_size=5,
            device=torch.device("cpu"), generator=torch.Generator().manual_seed(1),
        )


def test_cosine_learning_rate_warms_up_and_decays():
    values = [
        learning_rate_at_step(step, max_steps=10, warmup_steps=2,
                              learning_rate=1e-3, min_learning_rate=1e-4)
        for step in range(1, 11)
    ]
    assert values[0] == pytest.approx(5e-4)
    assert values[1] == pytest.approx(1e-3)
    assert values[-1] == pytest.approx(1e-4)
    assert all(values[i] >= values[i + 1] for i in range(1, len(values) - 1))


def test_evaluation_restores_training_mode():
    from aurora.modern_transformer import AuroraModernTransformer, ModernTransformerConfig
    from aurora.unified_training import evaluate_modern_model

    config = ModernTransformerConfig(
        vocab_size=64, block_size=8, d_model=16, n_layers=1,
        n_heads=2, n_kv_heads=1, ffn_hidden_size=32,
        target_parameters=1, max_parameters=10000,
    )
    model = AuroraModernTransformer(config)
    model.train()
    stream = TokenStream([torch.arange(32) % 64])
    loss = evaluate_modern_model(
        model, stream, batch_size=1, block_size=8, batches=1,
        device=torch.device("cpu"), generator=torch.Generator().manual_seed(2),
    )
    assert loss > 0
    assert model.training is True


def test_training_runtime_has_separate_modern_architecture_entrypoint():
    from pathlib import Path

    assert Path("scripts/train_modern_foundation.py").is_file()
    assert Path("aurora/unified_training.py").is_file()


def test_weighted_sampler_prefers_higher_weight_document():
    stream = TokenStream(
        [torch.zeros(64, dtype=torch.long), torch.full((64,), 7, dtype=torch.long)],
        [0.001, 100.0],
    )
    generator = torch.Generator(device="cpu").manual_seed(123)
    inputs, _ = sample_token_batch(
        stream, batch_size=128, block_size=8, device=torch.device("cpu"),
        generator=generator,
    )
    assert torch.all(inputs == 7)


def test_weighted_sampler_rejects_misaligned_weights():
    stream = TokenStream([torch.arange(20), torch.arange(30, 50)], [1.0])
    with pytest.raises(UnifiedTrainingError, match="do not align"):
        sample_token_batch(
            stream, batch_size=2, block_size=6, device=torch.device("cpu"),
            generator=torch.Generator().manual_seed(3),
        )


def test_encode_samples_attaches_weights_to_document_chunks(tmp_path):
    source = tmp_path / "weighted.txt"
    validation = tmp_path / "validation.txt"
    test = tmp_path / "test.txt"
    source.write_text("training document", encoding="utf-8")
    validation.write_text("validation document", encoding="utf-8")
    test.write_text("test document", encoding="utf-8")
    samples = [
        TextSample("weighted-id", "source", "unused", source, "train"),
        TextSample("validation-id", "validation-source", "unused", validation, "validation"),
        TextSample("test-id", "test-source", "unused", test, "test"),
    ]
    streams = encode_samples(
        samples, FakeSentencePiece(), {"weighted-id": 4.5}
    )
    assert streams["train"].sampling_weights == [4.5]
    assert streams["validation"].sampling_weights == [1.0]
    assert streams["test"].sampling_weights == [1.0]


def test_modern_training_requires_explicit_candidate_authorization(tmp_path):
    import json
    from pathlib import Path
    from aurora.unified_training import train_modern_foundation_model

    config_path = tmp_path / "unauthorized-config.json"
    payload = json.loads(Path("configs/model-modern-70m-research.json").read_text(encoding="utf-8"))
    payload["promotion"]["training_authorized"] = False
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(UnifiedTrainingError, match="not authorized"):
        train_modern_foundation_model(
            config_path=config_path,
            tokenizer_model_path=tmp_path / "missing.model",
            manifest_path=tmp_path / "missing-manifest.json",
            corpus_root=tmp_path / "missing-corpus",
            rights_report_path=tmp_path / "missing-rights.json",
            tokenizer_receipt_path=tmp_path / "missing-tokenizer-receipt.json",
            output_dir=tmp_path / "output",
            max_steps=1,
            warmup_steps=0,
        )
