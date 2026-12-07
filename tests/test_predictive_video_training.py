import torch
import pytest

from aurora.predictive_video import VideoPredictiveLearner
from aurora.predictive_video_training import (
    PredictiveVideoTrainingError,
    run_predictive_video_epoch,
    train_predictive_video,
)


def _batch():
    return {
        "context_frames": torch.randn(2, 2, 3, 16, 16),
        "target_frames": torch.randn(2, 2, 3, 16, 16),
        "context_timestamps_seconds": torch.tensor([0.0, 0.5]),
        "target_timestamps_seconds": torch.tensor([1.0, 1.5]),
    }


def _model():
    return VideoPredictiveLearner(16, patch_size=8, num_heads=4, max_target_tokens=32)


def test_training_epoch_updates_parameters_and_counts_batches():
    model = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.predictor.query_position.weight.detach().clone()
    metrics = run_predictive_video_epoch(
        model, [_batch(), _batch(), _batch()],
        device=torch.device("cpu"), optimizer=optimizer,
        gradient_accumulation=2,
    )
    assert metrics["batches"] == 3
    assert metrics["optimizer_steps"] == 2
    assert metrics["target_tokens"] == 24
    assert not torch.equal(before, model.predictor.query_position.weight)


def test_evaluation_does_not_update_parameters_or_leave_eval_mode():
    model = _model()
    model.train()
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    metrics = run_predictive_video_epoch(
        model, [_batch()], device=torch.device("cpu")
    )
    assert metrics["batches"] == 1
    assert model.training
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())


def test_empty_iterator_is_rejected():
    with pytest.raises(PredictiveVideoTrainingError, match="no batches"):
        run_predictive_video_epoch(_model(), [], device=torch.device("cpu"))


def test_train_entrypoint_writes_checkpoint(tmp_path):
    checkpoint = tmp_path / "video.pt"
    result = train_predictive_video(
        _model(),
        train_batches=lambda: [_batch()],
        validation_batches=lambda: [_batch()],
        epochs=1,
        device_name="cpu",
        checkpoint_path=checkpoint,
    )
    assert result["epochs_completed"] == 1
    assert checkpoint.is_file()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["format"] == "aurora_predictive_video_v1"
    assert payload["epoch"] == 1
