import pytest
import torch

from aurora.multimodal_encoders import (
    AudioFrameEncoder,
    ImagePatchEncoder,
    SensorSequenceEncoder,
    VideoFrameEncoder,
)


def test_image_encoder_produces_shared_dimension_patch_tokens():
    encoder = ImagePatchEncoder(32, patch_size=8)
    encoded = encoder(torch.randn(2, 3, 32, 24))
    assert encoded.embeddings.shape == (2, 12, 32)
    encoded.validate(expected_hidden_size=32)


def test_audio_encoder_preserves_sample_rate_and_timing():
    encoder = AudioFrameEncoder(24, frame_size=16, hop_size=8)
    encoded = encoder(torch.randn(2, 1, 64), sample_rate_hz=16000)
    assert encoded.embeddings.shape == (2, 7, 24)
    assert encoded.segment_metadata["sample_rate_hz"] == 16000
    assert encoded.timestamps_seconds.shape == (7,)
    encoded.validate(expected_hidden_size=24)


def test_sensor_encoder_preserves_units_and_timestamps():
    encoder = SensorSequenceEncoder(5, 16)
    times = torch.tensor([0.0, 0.2, 0.4])
    encoded = encoder(torch.randn(2, 3, 5), timestamps_seconds=times, units="m/s^2")
    assert encoded.embeddings.shape == (2, 3, 16)
    assert encoded.segment_metadata["units"] == "m/s^2"
    encoded.validate(expected_hidden_size=16)


def test_video_encoder_preserves_frame_timestamps():
    encoder = VideoFrameEncoder(16, patch_size=8)
    frames = torch.randn(2, 3, 3, 16, 16)
    times = torch.tensor([0.0, 1.0, 2.0])
    encoded = encoder(frames, timestamps_seconds=times)
    assert encoded.embeddings.shape == (2, 12, 16)
    assert encoded.timestamps_seconds.shape == (12,)
    encoded.validate(expected_hidden_size=16)


def test_encoders_reject_non_finite_inputs():
    encoder = ImagePatchEncoder(8, patch_size=4)
    image = torch.zeros(1, 3, 8, 8)
    image[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        encoder(image)
