import pytest
import torch
from aurora.multimodal_training import ObjectiveBatch, MultimodalObjectiveScheduler
from aurora.task_objectives import register_default_objectives
from aurora.unified_multimodal_engine import (
    UnifiedMultimodalTrainingEngine, UnifiedTrainingEngineError, validate_training_provenance,
)


def provenance(**overrides):
    data = {"sample_id":"sample-001","source_id":"source-001","content_sha256":"a"*64,
        "split":"train","rights_status":"cleared","privacy_status":"approved",
        "quality_status":"approved","training_status":"approved","safety_status":"approved"}
    data.update(overrides)
    return data


def make_engine():
    model = torch.nn.Linear(3, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    scheduler = MultimodalObjectiveScheduler({"text":1.0,"images":1.0})
    register_default_objectives(scheduler)
    return model, UnifiedMultimodalTrainingEngine(model, optimizer, scheduler)


def test_provenance_requires_every_approval_and_train_split():
    good = ObjectiveBatch("text","next_token",{},provenance(),True)
    assert validate_training_provenance(good)["source_id"] == "source-001"
    for field,value in [("rights_status","pending"),("privacy_status","unknown"),
        ("quality_status","rejected"),("training_status","blocked"),
        ("safety_status","pending"),("split","validation")]:
        bad = ObjectiveBatch("text","next_token",{},provenance(**{field:value}),True)
        with pytest.raises(UnifiedTrainingEngineError):
            validate_training_provenance(bad)


def test_train_prepared_updates_shared_model():
    model, engine = make_engine()
    before = [p.detach().clone() for p in model.parameters()]
    raw = {"inputs":torch.randn(2,3),"targets":torch.randint(0,4,(2,2))}
    def prepare(shared, item):
        logits = shared(item["inputs"]).unsqueeze(1).expand(-1,2,-1)
        return ObjectiveBatch("text","next_token",
            {"logits":logits,"target_ids":item["targets"]},provenance(),True)
    result = engine.train_prepared([raw],prepare)
    assert result["status"] == "updated" and result["optimizer_updated"]
    assert result["step"] == 1 and result["family"] == "text"
    assert any(not torch.equal(a,b) for a,b in zip(before,model.parameters()))


def test_dry_run_never_updates_parameters():
    model, engine = make_engine()
    before = [p.detach().clone() for p in model.parameters()]
    logits = model(torch.randn(2,3)).unsqueeze(1).expand(-1,2,-1)
    batch = ObjectiveBatch("text","next_token",{"logits":logits,
        "target_ids":torch.randint(0,4,(2,2))},provenance(),True)
    result = engine.dry_run([batch])
    assert result["status"] == "dry_run" and not result["optimizer_updated"]
    assert engine.step_count == 0
    assert all(torch.equal(a,b) for a,b in zip(before,model.parameters()))


def test_non_train_split_blocked_before_optimizer():
    model, engine = make_engine()
    logits = model(torch.randn(2,3)).unsqueeze(1).expand(-1,2,-1)
    batch = ObjectiveBatch("text","next_token",{"logits":logits,
        "target_ids":torch.randint(0,4,(2,2))},provenance(split="test"),True)
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(UnifiedTrainingEngineError,match="train split"):
        engine.train_step([batch])
    assert all(torch.equal(a,b) for a,b in zip(before,model.parameters()))


def test_checkpoint_roundtrip_and_manifest_hash_binding(tmp_path):
    model, engine = make_engine()
    path = tmp_path/"aurora-engine.pt"
    manifest = "b"*64
    assert len(engine.save_checkpoint(path,manifest_sha256=manifest)) == 64
    restored_model, restored = make_engine()
    restored.resume_checkpoint(path,manifest_sha256=manifest)
    assert restored.step_count == engine.step_count
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),restored_model.parameters()))
    with pytest.raises(UnifiedTrainingEngineError,match="manifest hash differs"):
        restored.resume_checkpoint(path,manifest_sha256="c"*64)


def test_prepare_rejects_missing_approval_and_unregistered_task():
    _, engine = make_engine()
    with pytest.raises(UnifiedTrainingEngineError,match="quality_status"):
        engine.prepare([{}],lambda model,raw: ObjectiveBatch(
            "text","next_token",{},provenance(quality_status="pending"),True))
