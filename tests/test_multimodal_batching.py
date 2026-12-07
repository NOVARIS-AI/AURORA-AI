import hashlib
from pathlib import Path

import pytest
import torch

from aurora.multimodal_artifact_loader import DecodedArtifact
from aurora.multimodal_batching import (
    MultimodalBatchError,
    collate_decoded_artifacts,
)


def artifact(sample_id, modality="text", split="train", tokens=None):
    tokens = tokens or [1, 2, 3]
    return DecodedArtifact(
        sample_id=sample_id,
        source_id="source-" + sample_id,
        modality=modality,
        capability_lane="text_language" if modality == "text" else "images_diagrams",
        split=split,
        content_sha256=hashlib.sha256(sample_id.encode()).hexdigest(),
        tensors={"token_ids": torch.tensor([tokens], dtype=torch.long)},
        metadata={"sample_id": sample_id},
    )


def test_batches_pad_variable_length_sequences_and_preserve_masks_and_receipts():
    batches = collate_decoded_artifacts([
        artifact("a", tokens=[1, 2]),
        artifact("b", tokens=[3, 4, 5]),
    ])
    assert len(batches) == 1
    batch = batches[0]
    assert batch.tensors["token_ids"].tolist() == [[1, 2, 0], [3, 4, 5]]
    assert batch.valid_masks["token_ids"].tolist() == [[True, True, False], [True, True, True]]
    assert batch.sample_ids == ("a", "b")
    assert batch.source_ids == ("source-a", "source-b")
    assert len(batch.content_sha256) == 2


def test_never_mixes_modality_or_split():
    batches = collate_decoded_artifacts([
        artifact("a", split="train"),
        artifact("b", split="validation"),
        artifact("c", modality="images", split="train",
                 tokens=[1, 2]),
    ])
    assert {(b.modality, b.split) for b in batches} == {
        ("text", "train"), ("text", "validation"), ("images", "train")
    }


def test_fixed_shape_mismatch_fails_closed():
    a = artifact("a")
    b = DecodedArtifact("b", "source-b", "text", "text_language", "train",
        hashlib.sha256(b"b").hexdigest(),
        {"pixels": torch.zeros(1, 3, 8, 8)}, {})
    with pytest.raises(MultimodalBatchError):
        collate_decoded_artifacts([a, b])


def test_does_not_accept_non_decoded_or_empty_inputs():
    with pytest.raises(MultimodalBatchError):
        collate_decoded_artifacts([])
    with pytest.raises(MultimodalBatchError):
        collate_decoded_artifacts([object()])
