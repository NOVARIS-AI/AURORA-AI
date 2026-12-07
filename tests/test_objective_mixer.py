import pytest
import torch

from aurora.objective_mixer import ObjectiveMixer, ObjectiveMixerError


def test_mixer_combines_different_objectives_and_backpropagates():
    text = torch.tensor(2.0, requires_grad=True)
    video = torch.tensor(4.0, requires_grad=True)
    mixer = ObjectiveMixer({"autoregressive": 1.0, "latent_prediction": 3.0})
    result = mixer(
        {"autoregressive": text, "latent_prediction": video}, epoch=0
    )
    assert result["loss"].item() == pytest.approx(3.5)
    result["loss"].backward()
    assert text.grad is not None and video.grad is not None


def test_warmup_ramps_weights_and_renormalizes_active_objectives():
    mixer = ObjectiveMixer(
        {"text": 1.0, "alignment": 3.0},
        warmup_epochs={"alignment": 4},
    )
    assert mixer.effective_weights(0) == {"text": 1.0, "alignment": 0.0}
    assert mixer.effective_weights(2)["alignment"] == pytest.approx(1.5)
    result = mixer(
        {"text": torch.tensor(2.0), "alignment": torch.tensor(4.0)},
        epoch=2,
    )
    assert result["loss"].item() == pytest.approx(3.0)


def test_sparse_batches_are_allowed_but_unknown_names_are_not():
    mixer = ObjectiveMixer({"text": 1.0, "image": 1.0})
    assert mixer({"text": torch.tensor(1.0)})["loss"].item() == 1.0
    with pytest.raises(ObjectiveMixerError, match="unconfigured"):
        mixer({"audio": torch.tensor(1.0)})


@pytest.mark.parametrize("weights", [{}, {"x": -1.0}, {"x": float("nan")}])
def test_invalid_weights_rejected(weights):
    with pytest.raises(ObjectiveMixerError):
        ObjectiveMixer(weights)


def test_all_zero_or_warmed_up_objectives_rejected():
    mixer = ObjectiveMixer({"future": 1.0}, warmup_epochs={"future": 5})
    with pytest.raises(ObjectiveMixerError, match="positive effective"):
        mixer({"future": torch.tensor(2.0)}, epoch=0)


def test_non_scalar_or_nonfinite_loss_rejected():
    mixer = ObjectiveMixer({"text": 1.0})
    with pytest.raises(ObjectiveMixerError):
        mixer({"text": torch.tensor([1.0, 2.0])})
    with pytest.raises(ObjectiveMixerError):
        mixer({"text": torch.tensor(float("inf"))})
