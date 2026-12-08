from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aurora.tokenizer import ByteTokenizer, SentencePieceTokenizer
from aurora.scalable_model import ScalableModelConfig
from aurora.config import ModelConfig
from aurora.modality_encoders import AuroraSymbolicEncoder
from aurora.modality_decoders import AuroraByteDecoder
from aurora.multimodal_system import AuroraMultimodalSystem


def test_byte_tokenizer_remains_exact_utf8_round_trip():
    tokenizer = ByteTokenizer()
    text = "AURORA — Yoruba: Ẹ káàbọ̀ 🌍"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.vocab_size == 256


def test_sentencepiece_tokenizer_loads_versioned_model_and_round_trips(tmp_path, monkeypatch):
    model = tmp_path / "tokenizer.model"
    model.write_bytes(b"fixture-model")
    class Processor:
        def __init__(self, model_file):
            assert model_file == str(model.resolve())
        def get_piece_size(self):
            return 512
        def encode(self, text, out_type=int):
            return [300, 301, 302]
        def decode(self, ids):
            return "decoded fixture"
    monkeypatch.setitem(sys.modules, "sentencepiece", SimpleNamespace(
        SentencePieceProcessor=Processor
    ))
    tokenizer = SentencePieceTokenizer(model)
    assert tokenizer.name == "sentencepiece-v1"
    assert tokenizer.vocab_size == 512
    assert tokenizer.encode("hello") == [300, 301, 302]
    assert tokenizer.decode([300, 301]) == "decoded fixture"


def test_sentencepiece_tokenizer_rejects_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        SentencePieceTokenizer(tmp_path / "missing.model")


def test_scalable_and_multimodal_models_accept_sentencepiece_vocabulary():
    scalable = ScalableModelConfig(
        vocab_size=512, tokenizer="sentencepiece-v1", block_size=32,
        d_model=16, n_heads=4, n_layers=1, target_parameters=1,
        max_parameters=100_000,
    )
    assert scalable.vocab_size == 512
    config = ModelConfig(
        vocab_size=512, tokenizer="sentencepiece-v1", block_size=32,
        d_model=16, n_heads=4, n_layers=1,
    )
    encoder = AuroraSymbolicEncoder(embed_dim=16, vocab_size=512)
    decoder = AuroraByteDecoder(hidden_dim=16, vocab_size=512)
    tokens = torch.tensor([[300, 301, 302]], dtype=torch.long)
    assert encoder(tokens).shape == (1, 3, 16)
    assert decoder(torch.randn(1, 3, 16)).shape == (1, 3, 512)
    model = AuroraMultimodalSystem(
        config,
        structured_input_dims={"tables": 2},
        spatial_input_dims={"spatial_motion": 3},
        graph_node_feature_dim=2,
    )
    result = model("text", {"token_ids": tokens})
    assert result["logits"].shape == (1, 3, 512)



def test_scalable_transformer_generates_tokenizer_native_ids():
    from aurora.scalable_model import AuroraScalableTransformer
    config = ScalableModelConfig(
        vocab_size=512, tokenizer="sentencepiece-v1", block_size=16,
        d_model=16, n_heads=4, n_layers=1, target_parameters=1,
        max_parameters=100_000, gradient_checkpointing=False,
    )
    model = AuroraScalableTransformer(config).eval()
    prompt = torch.tensor([[300, 301]], dtype=torch.long)
    output = model.generate(prompt, max_new_tokens=3, temperature=0, top_k=None)
    assert output.shape == (1, 5)
    assert output.min() >= 0 and output.max() < 512
