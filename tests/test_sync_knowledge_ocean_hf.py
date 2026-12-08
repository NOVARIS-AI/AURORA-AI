import json
from pathlib import Path

import pytest

from scripts.sync_knowledge_ocean_hf import validate_candidate_pack


def _make_pack(root: Path, sample_path: str = "candidates/sample.txt"):
    pack = root / "candidate-pack"
    (pack / "candidates").mkdir(parents=True)
    (pack / "provenance").mkdir()
    (pack / "candidates" / "sample.txt").write_text("sample", encoding="utf-8")
    (pack / "provenance" / "sample.json").write_text("{}", encoding="utf-8")
    (pack / "candidate-manifest.json").write_text(json.dumps({
        "schema_version": 1,
        "samples": [{"path": sample_path, "provenance_path": "provenance/sample.json"}]
    }), encoding="utf-8")


def test_validate_candidate_pack_accepts_manifest_and_payload_paths(tmp_path):
    _make_pack(tmp_path)
    manifest = validate_candidate_pack(tmp_path)
    assert len(manifest["samples"]) == 1


def test_validate_candidate_pack_rejects_missing_manifest(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_candidate_pack(tmp_path)


def test_validate_candidate_pack_rejects_path_traversal(tmp_path):
    _make_pack(tmp_path, "../outside.txt")
    with pytest.raises(ValueError, match="Unsafe candidate path"):
        validate_candidate_pack(tmp_path)
