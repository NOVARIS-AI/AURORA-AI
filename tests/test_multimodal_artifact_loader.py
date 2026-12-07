import hashlib
import pytest
import torch
from aurora.multimodal_dataset import VerifiedSample
from aurora.multimodal_artifact_loader import ArtifactDecodeError, MODALITY_LANES, MODALITY_TO_LANE, ModalityArtifactDecoderRegistry

def make_sample(tmp_path, modality, payload, metadata=None):
    path=tmp_path/"asset.bin"; path.write_bytes(payload)
    return VerifiedSample("s1","src1",modality,"train",hashlib.sha256(payload).hexdigest(),
                          "application/octet-stream",metadata or {},path)

def test_21_lane_registry_is_complete():
    registry=ModalityArtifactDecoderRegistry()
    assert len(MODALITY_LANES)==21
    assert set(MODALITY_TO_LANE.values())==set(MODALITY_LANES)
    assert {"text","images","audio","speech","music","video","chemistry","physics","haptics"} <= set(registry.registered_modalities)

def test_text_decodes_to_byte_tokens_and_keeps_hash(tmp_path):
    raw=b"AURORA"; out=ModalityArtifactDecoderRegistry().decode(make_sample(tmp_path,"text",raw))
    assert out.capability_lane=="text_language"
    assert out.tensors["token_ids"].tolist()==[[65,85,82,79,82,65]]
    assert out.content_sha256==hashlib.sha256(raw).hexdigest()

def test_changed_bytes_are_rejected(tmp_path):
    item=make_sample(tmp_path,"text",b"approved"); item.artifact_path.write_bytes(b"changed")
    with pytest.raises(Exception,match="SHA-256 mismatch"): ModalityArtifactDecoderRegistry().decode(item)

def test_biology_uses_declared_alphabet(tmp_path):
    out=ModalityArtifactDecoderRegistry().decode(make_sample(tmp_path,"biological_sequences",b"ACGT",{"alphabet":"ACGT"}))
    assert out.tensors["token_ids"].tolist()==[[0,1,2,3]]

def test_video_without_reviewed_codec_fails_closed(tmp_path):
    with pytest.raises(ArtifactDecodeError,match="Expected recognized numeric"):
        ModalityArtifactDecoderRegistry().decode(make_sample(tmp_path,"video",b"opaque-video"))

def test_chemistry_json_numeric_values(tmp_path):
    out=ModalityArtifactDecoderRegistry().decode(make_sample(tmp_path,"chemistry",b'{"values":[[1,2],[3,4]]}'))
    assert out.tensors["values"].shape==(1,2,2)
    assert torch.isfinite(out.tensors["values"]).all()
