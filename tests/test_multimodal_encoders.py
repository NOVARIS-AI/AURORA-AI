import pytest
import torch

from aurora.multimodal_encoders import (
    AudioFrameEncoder,
    GraphStructureEncoder,
    ImagePatchEncoder,
    PointCloud3DEncoder,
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

def test_graph_encoder_preserves_node_masks_and_directed_graph_metadata():
    encoder = GraphStructureEncoder(4, 12, message_layers=2)
    nodes = torch.randn(2, 4, 4)
    adjacency = torch.zeros(2, 4, 4, dtype=torch.bool)
    adjacency[0, 0, 1] = True
    adjacency[0, 1, 2] = True
    adjacency[1, 0, 2] = True
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    encoded = encoder(
        nodes, adjacency, node_mask=mask,
        graph_type="molecular", node_feature_schema="atom_features_v1",
    )
    assert encoded.embeddings.shape == (2, 4, 12)
    assert torch.equal(encoded.attention_mask, mask)
    assert torch.count_nonzero(encoded.embeddings[0, 3]) == 0
    assert encoded.segment_metadata["edge_counts"] == [2, 1]
    assert encoded.segment_metadata["graph_type"] == "molecular"
    encoded.validate(expected_hidden_size=12)


def test_graph_encoder_rejects_edges_to_padded_nodes():
    encoder = GraphStructureEncoder(2, 8)
    nodes = torch.randn(1, 3, 2)
    adjacency = torch.zeros(1, 3, 3, dtype=torch.bool)
    adjacency[0, 0, 2] = True
    mask = torch.tensor([[1, 1, 0]], dtype=torch.bool)
    with pytest.raises(ValueError, match="padded or masked"):
        encoder(nodes, adjacency, node_mask=mask)


def test_point_cloud_encoder_preserves_coordinate_frame_units_and_mask():
    encoder = PointCloud3DEncoder(16, point_feature_count=2, fourier_bands=3)
    points = torch.randn(2, 5, 3)
    attributes = torch.randn(2, 5, 2)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    encoded = encoder(
        points, point_features=attributes, point_mask=mask,
        coordinate_frame="world_xyz", coordinate_units="meters",
    )
    assert encoded.embeddings.shape == (2, 5, 16)
    assert torch.equal(encoded.attention_mask, mask)
    assert torch.count_nonzero(encoded.embeddings[0, 3:]) == 0
    assert encoded.segment_metadata["coordinate_frame"] == "world_xyz"
    assert encoded.segment_metadata["coordinate_units"] == "meters"
    assert encoded.segment_metadata["scale_preserved"] is True
    encoded.validate(expected_hidden_size=16)


def test_point_cloud_encoder_requires_explicit_coordinate_semantics():
    encoder = PointCloud3DEncoder(8)
    with pytest.raises(ValueError, match="coordinate_frame"):
        encoder(torch.randn(1, 3, 3), coordinate_frame="", coordinate_units="meters")


def test_point_cloud_encoder_rejects_non_finite_coordinates():
    encoder = PointCloud3DEncoder(8)
    points = torch.zeros(1, 3, 3)
    points[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        encoder(points, coordinate_frame="world", coordinate_units="meters")

