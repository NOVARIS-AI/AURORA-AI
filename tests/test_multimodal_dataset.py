import hashlib
import json

import pytest

from aurora.multimodal_dataset import MultimodalDatasetError, load_verified_dataset


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def make_dataset(tmp_path):
    root = tmp_path / "stage"
    root.mkdir()
    records = []
    for sample_id, source, content in [
        ("s1", "src1", "alpha text"),
        ("s2", "src2", "beta text"),
        ("s3", "src3", "gamma text"),
    ]:
        (root / f"{sample_id}.txt").write_text(content, encoding="utf-8")
        raw = content.encode()
        records.append({
            "sample_id": sample_id,
            "source_id": source,
            "modality": "text",
            "artifact_ref": f"{sample_id}.txt",
            "media_type": "text/plain",
            "content_sha256": hashlib.sha256(raw).hexdigest(),
            "metadata": {"encoding": "utf-8"},
        })
    manifest = tmp_path / "manifest.json"
    intake = tmp_path / "intake.json"
    aaia = tmp_path / "aaia.json"
    splits = tmp_path / "splits.json"
    write_json(manifest, {"records": records})
    write_json(intake, {"results": [
        {
            "sample_id": r["sample_id"],
            "status": "aaia_approved_staged_for_modality_adapter",
            "content_sha256": r["content_sha256"],
            "modality": r["modality"],
            "artifact_ref": r["artifact_ref"],
            "aaia_candidate_id": f"candidate-{r['sample_id']}",
        } for r in records
    ]})
    write_json(aaia, {"algorithm": "AURORA_AAIA_UNIVERSAL_INTAKE_V1", "decisions": [
        {
            "candidate_id": "candidate-" + r["sample_id"],
            "kind": "traditional_training_data",
            "content_sha256": r["content_sha256"],
            "decision": "approved_for_learning",
            "may_enter_training_data": True,
        } for r in records
    ]})
    write_json(splits, {"assignments": [
        {"sample_id": "s1", "split": "train"},
        {"sample_id": "s2", "split": "validation"},
        {"sample_id": "s3", "split": "test"},
    ]})
    return root, manifest, intake, aaia, splits


def test_load_verified_dataset_rechecks_hashes_and_splits(tmp_path):
    root, manifest, intake, aaia, splits = make_dataset(tmp_path)
    samples, report = load_verified_dataset(
        manifest_path=manifest,
        staging_root=root,
        intake_report_path=intake,
        aaia_report_path=aaia,
        split_assignments_path=splits,
    )
    assert len(samples) == 3
    assert {sample.split for sample in samples} == {"train", "validation", "test"}
    assert report["source_isolated"] is True


def test_changed_artifact_is_rejected_at_read_time(tmp_path):
    root, manifest, intake, aaia, splits = make_dataset(tmp_path)
    (root / "s1.txt").write_text("changed after approval", encoding="utf-8")
    with pytest.raises(MultimodalDatasetError, match="changed after intake"):
        load_verified_dataset(
            manifest_path=manifest, staging_root=root,
            intake_report_path=intake, aaia_report_path=aaia, split_assignments_path=splits,
        )


def test_unapproved_sample_cannot_be_loaded(tmp_path):
    root, manifest, intake, aaia, splits = make_dataset(tmp_path)
    data = json.loads(intake.read_text())
    data["results"][0]["status"] = "blocked"
    write_json(intake, data)
    with pytest.raises(MultimodalDatasetError, match="exactly match"):
        load_verified_dataset(
            manifest_path=manifest, staging_root=root,
            intake_report_path=intake, aaia_report_path=aaia, split_assignments_path=splits,
        )
