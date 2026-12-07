import json
import pytest
from aurora.frontier_training_data import prepare_approved_frontier_text, FrontierPreparationError


def _record(root, sample_id, source_id, privacy="approved"):
    name = sample_id + ".json"
    (root / name).write_text(json.dumps({"question": "What is 2 + 2?", "answer": "4"}))
    return {"sample_id": sample_id, "source_id": source_id, "family": "reasoning",
        "artifact_ref": name, "source_context": {"rights_status": "cleared",
        "privacy_status": privacy, "quality_status": "approved", "training_status": "approved"}}


def test_only_approved_text_is_prepared_and_source_split_isolated(tmp_path):
    root = tmp_path / "staged"
    root.mkdir()
    rows = [_record(root, "one", "source-a"), _record(root, "two", "source-a"),
            _record(root, "three", "source-b", "pending")]
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "records": rows}))
    output = tmp_path / "prepared"
    report = prepare_approved_frontier_text(manifest, root, output)
    data = json.loads((output / "manifest.json").read_text())
    assert report["samples_prepared"] == 2
    assert len({x["split"] for x in data["samples"]}) == 1
    assert report["rejected"]["privacy_not_approved"] == 1
    assert report["multimodal_rows_flattened"] == 0


def test_unapproved_only_manifest_fails_closed(tmp_path):
    root = tmp_path / "staged"
    root.mkdir()
    row = _record(root, "one", "source-a", "pending")
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "records": [row]}))
    with pytest.raises(FrontierPreparationError):
        prepare_approved_frontier_text(manifest, root, tmp_path / "prepared")
