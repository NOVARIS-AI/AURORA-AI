import pytest
import torch
from torch import nn

from aurora.multimodal_generation import (
    GeneratedModality,
    GenerationError,
    GenerationRequest,
    ModalityGeneratorRegistry,
    TextNextTokenGenerator,
)


class _CustomGenerator:
    modality = "molecular_graphs"

    def generate(self, request):
        return GeneratedModality(
            modality=self.modality,
            payload={"nodes": [1, 2], "edges": [[0, 1]]},
            metadata={"format": "typed_graph"},
        )


def test_open_world_registry_accepts_new_modality_without_enum_changes():
    registry = ModalityGeneratorRegistry()
    registry.register(_CustomGenerator())
    request = GenerationRequest(
        "molecular_graphs",
        torch.randn(2, 3, 8),
        metadata={"units": "angstrom"},
    )
    output = registry.generate(request)
    assert output.modality == "molecular_graphs"
    assert output.payload["nodes"] == [1, 2]
    assert registry.registered_modalities == ("molecular_graphs",)


def test_text_next_token_generator_uses_shared_output_projection():
    head = nn.Linear(16, 32, bias=False)
    registry = ModalityGeneratorRegistry()
    registry.register(TextNextTokenGenerator(head))
    request = GenerationRequest(
        "text_and_code",
        torch.randn(2, 5, 16),
        metadata={"tokenizer": "byte-v1"},
    )
    output = registry.generate(request)
    assert output.payload["logits"].shape == (2, 32)
    assert output.payload["token_ids"].shape == (2, 1)
    assert output.metadata["operation"] == "next_token_prediction"
    assert output.metadata["autoregressive"] is False


def test_registry_rejects_unknown_modality():
    registry = ModalityGeneratorRegistry()
    with pytest.raises(GenerationError, match="No generator registered"):
        registry.generate(GenerationRequest("unknown_future_modality", torch.randn(1, 2, 4)))


def test_registry_rejects_generator_that_returns_wrong_modality():
    class WrongGenerator:
        modality = "images_and_diagrams"

        def generate(self, request):
            return GeneratedModality("audio_and_speech", torch.zeros(1))

    registry = ModalityGeneratorRegistry()
    registry.register(WrongGenerator())
    with pytest.raises(GenerationError, match="different modality"):
        registry.generate(GenerationRequest("images_and_diagrams", torch.randn(1, 2, 4)))


def test_modality_validator_runs_on_generated_output():
    registry = ModalityGeneratorRegistry()
    checked = []

    def validator(output, request):
        checked.append((output.modality, request.modality))
        assert output.metadata["format"] == "typed_graph"

    registry.register(_CustomGenerator(), validator=validator)
    registry.generate(GenerationRequest("molecular_graphs", torch.randn(1, 2, 8)))
    assert checked == [("molecular_graphs", "molecular_graphs")]


def test_generation_request_rejects_non_finite_hidden_states():
    hidden = torch.zeros(1, 2, 4)
    hidden[0, 0, 0] = float("nan")
    with pytest.raises(GenerationError, match="finite"):
        GenerationRequest("text_and_code", hidden).validate()
