import hashlib
import pytest
import torch
from aurora.multimodal_dataset import VerifiedSample
from aurora.multimodal_pipeline import run_verified_forward_pipeline, MultimodalPipelineError

class FakeModel(torch.nn.Module):
    def forward(self,modality,inputs,causal=True):
        return {"hidden":inputs["token_ids"].float()}

def sample(tmp_path, raw=b"hello", split="train"):
    path=tmp_path/"text.bin"; path.write_bytes(raw)
    return VerifiedSample("s1","src1","text",split,hashlib.sha256(raw).hexdigest(),
                          "text/plain",{},path)

def test_pipeline_runs_verified_sample_through_decode_and_model(tmp_path):
    report=run_verified_forward_pipeline(FakeModel(),[sample(tmp_path)])
    assert report.decoded_count==report.forwarded_count==1
    assert report.by_modality=={"text":1}
    assert report.by_split=={"train":1}
    assert report.results[0].outputs["hidden"].shape==(1,5)

def test_pipeline_rejects_unverified_input(tmp_path):
    with pytest.raises(MultimodalPipelineError,match="VerifiedSample"):
        run_verified_forward_pipeline(FakeModel(),[object()])

def test_pipeline_rejects_empty_dataset():
    with pytest.raises(MultimodalPipelineError,match="At least one"):
        run_verified_forward_pipeline(FakeModel(),[])
