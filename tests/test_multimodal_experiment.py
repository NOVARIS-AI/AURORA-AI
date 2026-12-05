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



def test_synthetic_smoke_launch_exercises_optimizer_checkpoint_and_test_split(tmp_path):
    root, manifest, intake, aaia, splits = make_corpus(tmp_path)
    report = run_multimodal_experiment(
        manifest_path=manifest, staging_root=root, intake_report_path=intake,
        aaia_report_path=aaia, split_assignments_path=splits, output_dir=tmp_path / "run",
        launch=True, epochs=1, patience=1, d_model=16, n_heads=4, n_layers=1, block_size=32,
        device_name="cpu",
    )
    assert report["status"] == "training_completed"
    assert report["training_started"] is True
    assert report["training"]["epochs_completed"] == 1
    assert report["test_evaluation"]["batch_count"] == 1
    assert (tmp_path / "run" / "aurora-multimodal-best.pt").exists()
