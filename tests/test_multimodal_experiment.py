import hashlib
import json

import pytest

from aurora.multimodal_experiment import MultimodalExperimentError, run_multimodal_experiment


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def make_corpus(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    records = []
    for split, sid in [("train", "s1"), ("validation", "s2"), ("test", "s3")]:
        text = f"sample text for {sid} and AURORA."
        (root / f"{sid}.txt").write_text(text, encoding="utf-8")
        digest = hashlib.sha256(text.encode()).hexdigest()
        records.append({
            "sample_id": sid, "source_id": f"source-{sid}", "modality": "text",
            "artifact_ref": f"{sid}.txt", "media_type": "text/plain",
            "content_sha256": digest, "metadata": {"encoding": "utf-8"},
        })
    manifest, intake, aaia, splits = [tmp_path / f"{name}.json" for name in ("manifest", "intake", "aaia", "splits")]
    write_json(manifest, {"records": records})
    write_json(intake, {"results": [
        {"sample_id": r["sample_id"], "status": "aaia_approved_staged_for_modality_adapter",
         "content_sha256": r["content_sha256"], "modality": r["modality"],
         "artifact_ref": r["artifact_ref"], "aaia_candidate_id": "c-" + r["sample_id"]}
        for r in records
    ]})
    write_json(aaia, {"algorithm": "AURORA_AAIA_UNIVERSAL_INTAKE_V1", "decisions": [
        {"candidate_id": "c-" + r["sample_id"], "kind": "traditional_training_data",
         "content_sha256": r["content_sha256"], "decision": "approved_for_learning",
         "may_enter_training_data": True}
        for r in records
    ]})
    write_json(splits, {"assignments": [
        {"sample_id": r["sample_id"], "split": split}
        for r, split in zip(records, ("train", "validation", "test"))
    ]})
    return root, manifest, intake, aaia, splits


def test_balanced_sample_order_equalises_modalities_deterministically():
    from types import SimpleNamespace
    from collections import Counter
    from aurora.multimodal_experiment import _balanced_sample_order
    samples = [SimpleNamespace(modality='text', sample_id=f't{i}') for i in range(4)]
    samples += [SimpleNamespace(modality='images', sample_id='i0')]
    first = _balanced_sample_order(samples, 17)
    second = _balanced_sample_order(samples, 17)
    assert Counter(item.modality for item in first) == {'text': 4, 'images': 4}
    assert [item.sample_id for item in first] == [item.sample_id for item in second]

def test_preflight_does_not_start_training(tmp_path):
    root, manifest, intake, aaia, splits = make_corpus(tmp_path)
    report = run_multimodal_experiment(
        manifest_path=manifest, staging_root=root, intake_report_path=intake,
        aaia_report_path=aaia, split_assignments_path=splits, output_dir=tmp_path / "out",
        launch=False, d_model=16, n_heads=4, n_layers=1, block_size=32,
    )
    assert report["status"] == "preflight_passed_waiting_for_explicit_launch"
    assert report["training_started"] is False
    assert report["weights_changed"] is False


def test_each_modality_requires_all_three_splits(tmp_path):
    root, manifest, intake, aaia, splits = make_corpus(tmp_path)
    data = json.loads(splits.read_text())
    data["assignments"].pop()
    write_json(splits, data)
    with pytest.raises(ValueError, match="exactly one split assignment"):
        run_multimodal_experiment(
            manifest_path=manifest, staging_root=root, intake_report_path=intake,
            aaia_report_path=aaia, split_assignments_path=splits, output_dir=tmp_path / "out",
            launch=False, d_model=16, n_heads=4, n_layers=1, block_size=32,
        )



def test_launch_without_rights_receipt_is_blocked(tmp_path):
    root, manifest, intake, aaia, splits = make_corpus(tmp_path)
    with pytest.raises(MultimodalExperimentError, match="rights-clearance report is required"):
        run_multimodal_experiment(
            manifest_path=manifest, staging_root=root, intake_report_path=intake,
            aaia_report_path=aaia, split_assignments_path=splits, output_dir=tmp_path / "run",
            launch=True, epochs=1, patience=1, d_model=16, n_heads=4, n_layers=1, block_size=32,
            device_name="cpu",
        )


def test_synthetic_smoke_launch_exercises_optimizer_checkpoint_and_test_split(tmp_path):
    root, manifest, intake, aaia, splits = make_corpus(tmp_path)
    records = json.loads(manifest.read_text())["records"]
    rights = tmp_path / "rights.json"
    write_json(rights, {
        "schema_version": 1,
        "purpose": "aurora_model_training",
        "clearances": [{
            "sample_id": r["sample_id"],
            "source_id": r["source_id"],
            "content_sha256": r["content_sha256"],
            "status": "approved_for_model_training",
            "scope": "model_training",
            "permission_basis": "synthetic test fixture permission",
            "rights_holder_or_authority": "test fixture",
            "license_or_permission_reference": "synthetic-test-only",
            "reviewed_by": "automated-test",
            "reviewed_at": "2026-12-06T00:00:00Z",
            "evidence_urls": ["https://example.org/test-fixture"],
        } for r in records],
    })
    report = run_multimodal_experiment(
        manifest_path=manifest, staging_root=root, intake_report_path=intake,
        aaia_report_path=aaia, split_assignments_path=splits, output_dir=tmp_path / "run",
        launch=True, epochs=1, patience=1, d_model=16, n_heads=4, n_layers=1, block_size=32,
        device_name="cpu", rights_report_path=rights,
    )
    assert report["status"] == "training_completed"
    assert report["training_started"] is True
    assert report["training"]["epochs_completed"] == 1
    assert report["test_evaluation"]["batch_count"] == 1
    assert (tmp_path / "run" / "aurora-multimodal-best.pt").exists()



def test_balanced_sample_order_uses_source_frequency_and_explicit_weights():
    from types import SimpleNamespace
    from collections import Counter
    from aurora.multimodal_experiment import _balanced_sample_order
    samples = [
        SimpleNamespace(modality="text", sample_id=f"a{i}", source_id="large", metadata={})
        for i in range(8)
    ]
    samples += [
        SimpleNamespace(modality="text", sample_id=f"b{i}", source_id="small", metadata={})
        for i in range(2)
    ]
    first = _balanced_sample_order(samples, 23)
    second = _balanced_sample_order(samples, 23)
    counts = Counter(item.source_id for item in first)
    assert len(first) == 10
    assert counts["small"] > 0
    assert [item.sample_id for item in first] == [item.sample_id for item in second]


def test_balanced_sample_order_rejects_invalid_explicit_weights():
    from types import SimpleNamespace
    from aurora.multimodal_experiment import _balanced_sample_order, MultimodalExperimentError
    samples = [
        SimpleNamespace(modality="text", sample_id="a", source_id="one", metadata={"sampling_weight": 0}),
        SimpleNamespace(modality="images", sample_id="b", source_id="two", metadata={}),
    ]
    with pytest.raises(MultimodalExperimentError, match="invalid positive sampling_weight"):
        _balanced_sample_order(samples, 1)
