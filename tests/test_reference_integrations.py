import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from aurora.multimodal_adapters import ModalityAdapterError, ModalityInput
from aurora.reference_integrations import (
    TransformersFeatureAdapter,
    VJEPA2VideoAdapter,
    load_qwen3_omni,
)


def test_qwen_loader_imports_official_transformers_classes_lazily(monkeypatch):
    calls = {}

    class FakeModel:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            calls["model"] = (checkpoint, kwargs)
            return "model"

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            calls["processor"] = (checkpoint, kwargs)
            return "processor"

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            Qwen3OmniMoeForConditionalGeneration=FakeModel,
            Qwen3OmniMoeProcessor=FakeProcessor,
        ),
    )
    model, processor = load_qwen3_omni(
        "reviewed/checkpoint",
        model_kwargs={"dtype": "auto"},
        processor_kwargs={"use_fast": True},
    )
    assert (model, processor) == ("model", "processor")
    assert calls["model"] == ("reviewed/checkpoint", {"dtype": "auto"})
    assert calls["processor"] == ("reviewed/checkpoint", {"use_fast": True})


def test_vjepa_adapter_conforms_to_encoded_modality_contract(monkeypatch):
    class FakeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))

        def forward(self, **kwargs):
            assert "pixel_values_videos" in kwargs
            return SimpleNamespace(
                last_hidden_state=torch.ones((1, 5, 8), device=self.anchor.device)
            )

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            return cls()

        def __call__(self, *, videos, return_tensors):
            assert len(videos) == 1 and len(videos[0]) == 2
            assert return_tensors == "pt"
            return {"pixel_values_videos": torch.ones((1, 2, 3, 4, 4))}

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            return FakeEncoder()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModel=FakeAutoModel, AutoVideoProcessor=FakeProcessor),
    )
    adapter = VJEPA2VideoAdapter("facebook/vjepa2-vitg-fpc64-256")
    encoded = adapter.encode(
        ModalityInput(
            "video",
            {"frames": [object(), object()], "timestamps_seconds": [0.0, 1.0]},
        ),
        hidden_size=8,
    )
    assert encoded.embeddings.shape == (1, 5, 8)
    assert encoded.attention_mask.shape == (1, 5)
    assert encoded.timestamps_seconds is None
    assert encoded.segment_metadata["source_frame_timestamps_seconds"].tolist() == [0.0, 1.0]
    assert encoded.segment_metadata["upstream"] == "facebookresearch/vjepa2"
    assert not adapter.encoder.training


def test_vjepa_adapter_requires_explicit_projection_for_width_mismatch(monkeypatch):
    class FakeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))

        def forward(self, **kwargs):
            return SimpleNamespace(last_hidden_state=torch.ones((1, 2, 6)))

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            return cls()

        def __call__(self, **kwargs):
            return {"pixel_values_videos": torch.ones((1, 1))}

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            return FakeEncoder()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModel=FakeAutoModel, AutoVideoProcessor=FakeProcessor),
    )
    adapter = VJEPA2VideoAdapter("checkpoint")
    with pytest.raises(ModalityAdapterError, match="supply a projection"):
        adapter.encode(ModalityInput("video", {"frames": [object()]}), hidden_size=8)


def test_vjepa_adapter_rejects_missing_frames(monkeypatch):
    class FakeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            return cls()

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            return FakeEncoder()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModel=FakeAutoModel, AutoVideoProcessor=FakeProcessor),
    )
    adapter = VJEPA2VideoAdapter("checkpoint")
    with pytest.raises(ModalityAdapterError, match="decoded frames"):
        adapter.encode(ModalityInput("video", {}), hidden_size=8)


def test_generic_transformers_adapter_handles_audio_or_image_sequence_features(monkeypatch):
    calls = {}

    class FakeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))

        def forward(self, **kwargs):
            calls["model_inputs"] = kwargs
            return SimpleNamespace(
                last_hidden_state=torch.ones((2, 3, 6), device=self.anchor.device)
            )

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            calls["processor_checkpoint"] = checkpoint
            return cls()

        def __call__(self, *, audio, return_tensors):
            assert return_tensors == "pt"
            return {
                "input_values": torch.ones((2, 12)),
                "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
            }

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            calls["model_checkpoint"] = checkpoint
            return FakeEncoder()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModel=FakeAutoModel, AutoProcessor=FakeProcessor),
    )
    adapter = TransformersFeatureAdapter("audio", "reviewed/audio-checkpoint")
    encoded = adapter.encode(
        ModalityInput("audio", {"audio": [torch.zeros(12), torch.zeros(12)]}),
        hidden_size=6,
    )
    assert encoded.embeddings.shape == (2, 3, 6)
    assert encoded.attention_mask.tolist() == [[1, 1, 1], [1, 1, 0]]
    assert calls["processor_checkpoint"] == "reviewed/audio-checkpoint"
    assert calls["model_checkpoint"] == "reviewed/audio-checkpoint"
    assert not adapter.encoder.training


def test_generic_transformers_adapter_preserves_unaligned_source_timestamps(monkeypatch):
    class FakeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))

        def forward(self, **kwargs):
            return SimpleNamespace(last_hidden_state=torch.ones((1, 4, 8)))

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            return cls()

        def __call__(self, *, text, return_tensors):
            return {"input_ids": torch.ones((1, 4), dtype=torch.long)}

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            return FakeEncoder()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModel=FakeAutoModel, AutoProcessor=FakeProcessor),
    )
    adapter = TransformersFeatureAdapter("text", "reviewed/text-checkpoint")
    encoded = adapter.encode(
        ModalityInput(
            "text",
            {"text": ["a sample"], "timestamps_seconds": [0.0, 0.5]},
        ),
        hidden_size=8,
    )
    assert encoded.timestamps_seconds is None
    assert encoded.segment_metadata["source_timestamps_seconds"].tolist() == [0.0, 0.5]


def test_generic_transformers_adapter_rejects_pooled_only_outputs(monkeypatch):
    class FakeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))

        def forward(self, **kwargs):
            return SimpleNamespace(pooler_output=torch.ones((1, 8)))

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            return cls()

        def __call__(self, **kwargs):
            return {"input_ids": torch.ones((1, 2), dtype=torch.long)}

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, checkpoint, **kwargs):
            return FakeEncoder()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModel=FakeAutoModel, AutoProcessor=FakeProcessor),
    )
    adapter = TransformersFeatureAdapter("text", "reviewed/text-checkpoint")
    with pytest.raises(ModalityAdapterError, match="sequence features"):
        adapter.encode(ModalityInput("text", {"text": ["sample"]}), hidden_size=8)

