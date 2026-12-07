import pytest
import torch

from aurora.modality_rendering import assemble_image_patches, assemble_video_patches
from aurora.multimodal_generation import GenerationError


def test_image_patch_assembly_restores_raster_layout():
    patches = torch.arange(1 * 4 * 1 * 2 * 2).reshape(1, 4, 1, 2, 2)
    image = assemble_image_patches(patches, grid_height=2, grid_width=2)
    assert image.shape == (1, 1, 4, 4)
    assert torch.equal(image[0, 0, :2, :2], patches[0, 0, 0])


def test_video_patch_assembly_restores_frame_layout():
    patches = torch.randn(2, 3, 4, 3, 2, 2)
    video = assemble_video_patches(patches, grid_height=2, grid_width=2)
    assert video.shape == (2, 3, 3, 4, 4)


def test_patch_assembly_rejects_wrong_grid():
    with pytest.raises(GenerationError, match="match the patch count"):
        assemble_image_patches(torch.randn(1, 3, 3, 4, 4), grid_height=2, grid_width=2)
