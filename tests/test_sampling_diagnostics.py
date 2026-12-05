from types import SimpleNamespace

from aurora.multimodal_experiment import _sampling_diagnostics


def test_sampling_diagnostics_exposes_oversampling_without_hiding_repeats():
    samples = [SimpleNamespace(modality="text") for _ in range(6)]
    samples += [SimpleNamespace(modality="images") for _ in range(2)]

    report = _sampling_diagnostics(samples)

    assert report["presentations_per_modality_per_epoch"] == 6
    assert report["modalities"]["text"]["oversampling_factor"] == 1.0
    assert report["modalities"]["images"]["oversampling_factor"] == 3.0
    assert report["modalities"]["images"]["will_repeat_samples"] is True
    assert "do not create new knowledge" in report["warning"]
