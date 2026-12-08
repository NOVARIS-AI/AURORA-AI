import pytest
import torch
from aurora import AuroraTransformer,ModelConfig
from aurora.local_benchmark import evaluate_native_checkpoint

def make_checkpoint(path,training_hash="0"*64):
    config=ModelConfig(vocab_size=256,block_size=8,d_model=16,n_heads=2,n_layers=1,dropout=0.0)
    model=AuroraTransformer(config)
    torch.save({"model_config":config.to_dict(),"model_state_dict":model.state_dict(),
        "training_data_sha256":training_hash},path)

def test_local_native_evaluation_emits_reproducible_evidence(tmp_path):
    checkpoint=tmp_path/"model.pt"; data=tmp_path/"heldout.txt"
    make_checkpoint(checkpoint); data.write_text("A separate held out evaluation corpus.",encoding="utf-8")
    result=evaluate_native_checkpoint(checkpoint,data,"local/test-set","permission documented")
    assert result["suite_id"]=="aurora_byte_lm_eval"
    assert result["test_count"]>0 and result["metrics"]["perplexity"]>0
    assert len(result["model_revision"])==64 and len(result["dataset_revision"])==64
    assert result["training_performed"] is False and result["weights_modified"] is False

def test_same_training_and_evaluation_file_is_rejected(tmp_path):
    checkpoint=tmp_path/"model.pt"; data=tmp_path/"data.txt"
    data.write_text("same content",encoding="utf-8")
    import hashlib
    make_checkpoint(checkpoint,hashlib.sha256(data.read_bytes()).hexdigest())
    with pytest.raises(ValueError,match="matches the checkpoint training data"):
        evaluate_native_checkpoint(checkpoint,data,"local/test","permission")

def test_missing_evaluation_permission_is_rejected(tmp_path):
    checkpoint=tmp_path/"model.pt"; data=tmp_path/"data.txt"
    make_checkpoint(checkpoint); data.write_text("held out",encoding="utf-8")
    with pytest.raises(ValueError,match="evaluation_permission"):
        evaluate_native_checkpoint(checkpoint,data,"local/test","")
