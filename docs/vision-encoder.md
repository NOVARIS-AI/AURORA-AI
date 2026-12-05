# AURORA vision encoder prototype

## What is implemented

`aurora/vision.py` contains a small trainable Vision Transformer-style patch encoder:

- Accepts floating-point RGB image batches shaped `[batch, 3, height, width]`.
- Uses a strided convolution to convert image patches into learned feature vectors.
- Prepends a learned class token.
- Adds learned 2D positional embeddings, interpolated for smaller rectangular image sizes.
- Returns a sequence shaped `[batch, 1 + patch_count, embed_dim]`.
- The output can be passed through the `image` projector in `AuroraMultimodalBackbone`.

## What is not implemented

This encoder starts with random weights. It is not pretrained and does not yet understand image content reliably. It has no image-text contrastive objective, OCR head, captioning head, visual question-answering head, image decoder, or approved image training dataset. Those are separate work items.

## Input contract

The caller must decode images with a trusted image library, convert them to RGB, resize/crop them to a supported size, convert them to floating point, and apply a documented normalisation policy. The encoder checks shape, patch divisibility, configured maximum dimensions, and finite values; it does not decode untrusted image files itself.

## Minimal integration

```python
import torch
from aurora.vision import AuroraVisionEncoder
from aurora.multimodal_model import AuroraMultimodalBackbone
from aurora.config import ModelConfig

vision = AuroraVisionEncoder(image_size=128, patch_size=16, embed_dim=128)
core = AuroraMultimodalBackbone(
    ModelConfig(),
    {"image": 128},
)
pixels = torch.rand(2, 3, 128, 128)
visual_features = vision(pixels)
visual_tokens = core.embed_modality("image", visual_features)
hidden = core.forward_embeds(visual_tokens)
```

The vision encoder and backbone are independently initialised trainable components. Training them jointly requires an approved dataset, an explicit learning objective, a held-out evaluation set, and a reproducible training adapter. No training run is launched by this module.
