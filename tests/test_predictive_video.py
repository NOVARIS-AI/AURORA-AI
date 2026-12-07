import pytest
import torch

from aurora.multimodal_adapters import ModalityAdapterError
from aurora.predictive_video import CrossAttentionPredictor, VideoPredictiveLearner


def _clips():
    context = torch.randn(2, 2, 3, 16, 16)
    target = torch.randn(2, 2, 3, 16, 16)
    context_times = torch.tensor([0.0, 0.5])
    target_times = torch.tensor([1.0, 1.5])
    return context, target, context_times, target_times


def test_predictive_video_forward_shapes_and_gradients():
    model = VideoPredictiveLearner(
        16, patch_size=8, num_heads=4, max_target_tokens=32
    )
    context, target, context_times, target_times = _clips()
    output = model(
        context, target,
        context_timestamps_seconds=context_times,
        target_timestamps_seconds=target_times,
    )
    assert output.predictions.shape == output.target_latents.shape == (2, 8, 16)
    assert torch.isfinite(output.loss)
    output.loss.backward()
    assert model.predictor.cross_attention.in_proj_weight.grad is not None
    assert model.encoder.image_encoder.projection.weight.grad is not None
    assert model.encoder.image_encoder.projection.weight.grad.abs().sum() > 0


def test_target_branch_is_stop_gradient():
    model = VideoPredictiveLearner(
        16, patch_size=8, num_heads=4, max_target_tokens=32
    )
    context, target, context_times, target_times = _clips()
    output = model(
        context, target,
        context_timestamps_seconds=context_times,
        target_timestamps_seconds=target_times,
    )
    assert not output.target_latents.requires_grad


def test_target_mask_selects_only_requested_patch_tokens():
    model = VideoPredictiveLearner(
        16, patch_size=8, num_heads=4, max_target_tokens=32
    )
    context, target, context_times, target_times = _clips()
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, :2] = True
    output = model(
        context, target,
        context_timestamps_seconds=context_times,
        target_timestamps_seconds=target_times,
        target_mask=mask,
    )
    assert torch.isfinite(output.loss)


def test_rejects_target_clip_that_is_not_in_the_future():
    model = VideoPredictiveLearner(
        16, patch_size=8, num_heads=4, max_target_tokens=32
    )
    context, target, context_times, _ = _clips()
    with pytest.raises(ModalityAdapterError, match="strictly after"):
        model(
            context, target,
            context_timestamps_seconds=context_times,
            target_timestamps_seconds=torch.tensor([0.5, 1.0]),
        )


def test_predictor_rejects_all_masked_context():
    predictor = CrossAttentionPredictor(16, num_heads=4, max_target_tokens=8)
    context = torch.randn(2, 4, 16)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    with pytest.raises(ModalityAdapterError, match="at least one"):
        predictor(context, target_length=3, context_mask=mask)


def test_predictor_rejects_target_length_over_limit():
    predictor = CrossAttentionPredictor(16, num_heads=4, max_target_tokens=4)
    with pytest.raises(ModalityAdapterError, match="Target token count"):
        predictor(torch.randn(1, 2, 16), target_length=5)
