import pytest
import torch

from aurora.multimodal_adapters import EncodedModality, ModalityAdapterError
from aurora.cross_modal_fusion import CrossModalFusion, symmetric_cross_modal_alignment_loss


def _encoded(name, values, mask=None, times=None):
    batch, length, hidden = values.shape
    if mask is None:
        mask = torch.ones(batch, length, dtype=torch.bool)
    return EncodedModality(name, values, mask, timestamps_seconds=times)


def test_fuses_multiple_modalities_and_returns_spans_and_mask():
    model = CrossModalFusion(16, ["text", "image", "audio"], n_heads=4, n_layers=1)
    text = _encoded("text", torch.randn(2, 3, 16))
    image = _encoded("image", torch.randn(2, 2, 16),
                     torch.tensor([[1, 1], [1, 0]], dtype=torch.bool))
    audio = _encoded("audio", torch.randn(2, 4, 16))
    output = model([text, image, audio])
    assert output.hidden_states.shape == (2, 9, 16)
    assert output.attention_mask.shape == (2, 9)
    assert output.pooled.shape == (2, 16)
    assert output.modality_slices == {"text": (0, 3), "image": (3, 5), "audio": (5, 9)}
    assert output.attention_mask[1, 4].item() is False


def test_timestamp_features_support_sequence_and_batched_times():
    model = CrossModalFusion(8, ["video", "audio"], n_heads=2, n_layers=1)
    video = _encoded("video", torch.randn(2, 3, 8),
                     times=torch.tensor([0.0, 0.5, 1.0]))
    audio = _encoded("audio", torch.randn(2, 2, 8),
                     times=torch.tensor([[2.0, 2.5], [3.0, 4.0]]))
    output = model([video, audio])
    assert torch.isfinite(output.hidden_states).all()


def test_fusion_rejects_unknown_duplicate_and_incompatible_segments():
    model = CrossModalFusion(8, ["image", "audio"], n_heads=2, n_layers=1)
    image = _encoded("image", torch.randn(1, 2, 8))
    with pytest.raises(ModalityAdapterError, match="Unconfigured"):
        model([_encoded("video", torch.randn(1, 2, 8))])
    with pytest.raises(ModalityAdapterError, match="Duplicate"):
        model([image, image])
    with pytest.raises(ModalityAdapterError, match="batch"):
        model([image, _encoded("audio", torch.randn(2, 2, 8))])


def test_fusion_rejects_all_masked_samples_and_sequence_overflow():
    model = CrossModalFusion(8, ["image"], n_heads=2, n_layers=1, max_sequence_length=3)
    empty = _encoded("image", torch.randn(1, 2, 8), torch.zeros(1, 2, dtype=torch.bool))
    with pytest.raises(ModalityAdapterError, match="at least one"):
        model([empty])
    too_long = _encoded("image", torch.randn(1, 4, 8))
    with pytest.raises(ModalityAdapterError, match="max_sequence_length"):
        model([too_long])


def test_symmetric_alignment_loss_is_finite_and_differentiable():
    left = torch.randn(4, 12, requires_grad=True)
    right = torch.randn(4, 12, requires_grad=True)
    loss = symmetric_cross_modal_alignment_loss(left, right)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert left.grad is not None and right.grad is not None


def test_alignment_loss_rejects_single_pair_and_invalid_temperature():
    with pytest.raises(ValueError, match="at least two"):
        symmetric_cross_modal_alignment_loss(torch.randn(1, 4), torch.randn(1, 4))
    with pytest.raises(ValueError, match="temperature"):
        symmetric_cross_modal_alignment_loss(torch.randn(2, 4), torch.randn(2, 4), temperature=0)
