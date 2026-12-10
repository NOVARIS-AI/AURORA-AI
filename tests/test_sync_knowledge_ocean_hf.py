import json
import sys
import types
from pathlib import Path

import pytest

from scripts.sync_knowledge_ocean_hf import CANDIDATE_MANIFEST, restore, validate_candidate_pack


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


class _RepositoryNotFoundError(Exception):
    pass


def _install_fake_hub(monkeypatch, *, exists=True, private=True, files=(), write_pack=None):
    """Replace huggingface_hub with a fake so restore() runs without network or the package."""
    downloads = []

    class FakeApi:
        def __init__(self, token=None):
            pass

        def repo_info(self, repo_id, repo_type):
            if not exists:
                raise _RepositoryNotFoundError(repo_id)
            return types.SimpleNamespace(private=private)

        def list_repo_files(self, repo_id, repo_type):
            return list(files)

    def snapshot_download(repo_id, repo_type, token, local_dir, ignore_patterns):
        downloads.append(Path(local_dir))
        if write_pack is not None:
            write_pack(Path(local_dir))

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = FakeApi
    hub.snapshot_download = snapshot_download
    utils = types.ModuleType("huggingface_hub.utils")
    utils.RepositoryNotFoundError = _RepositoryNotFoundError
    hub.utils = utils
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.utils", utils)
    return downloads


def _make_cache(target: Path):
    target.mkdir(parents=True)
    (target / "old-cache.txt").write_text("keep me", encoding="utf-8")


def test_restore_treats_an_empty_remote_repository_as_a_first_run(tmp_path, monkeypatch):
    downloads = _install_fake_hub(monkeypatch, files=[".gitattributes", "README.md"])
    target = tmp_path / "cumulative"
    _make_cache(target)
    message = restore("org/empty", "token", target)
    assert "no corpus snapshot yet" in message
    assert downloads == []
    assert (target / "old-cache.txt").read_text(encoding="utf-8") == "keep me"


def test_restore_still_handles_a_missing_repository(tmp_path, monkeypatch):
    _install_fake_hub(monkeypatch, exists=False)
    assert "No remote corpus snapshot exists yet" in restore("org/missing", "token", tmp_path / "cumulative")


def test_restore_refuses_a_public_repository(tmp_path, monkeypatch):
    _install_fake_hub(monkeypatch, private=False, files=[CANDIDATE_MANIFEST])
    with pytest.raises(PermissionError):
        restore("org/public", "token", tmp_path / "cumulative")


def test_restore_replaces_the_cache_with_a_valid_snapshot(tmp_path, monkeypatch):
    _install_fake_hub(monkeypatch, files=[CANDIDATE_MANIFEST], write_pack=_make_pack)
    target = tmp_path / "cumulative"
    _make_cache(target)
    assert restore("org/data", "token", target).startswith("Restored private corpus snapshot")
    assert not (target / "old-cache.txt").exists()
    assert len(validate_candidate_pack(target)["samples"]) == 1
    assert not (tmp_path / "cumulative.restore-tmp").exists()


def test_restore_keeps_the_cache_when_the_snapshot_is_corrupt(tmp_path, monkeypatch):
    def corrupt(root: Path):
        _make_pack(root, "../outside.txt")

    _install_fake_hub(monkeypatch, files=[CANDIDATE_MANIFEST], write_pack=corrupt)
    target = tmp_path / "cumulative"
    _make_cache(target)
    with pytest.raises(ValueError, match="Unsafe candidate path"):
        restore("org/data", "token", target)
    assert (target / "old-cache.txt").read_text(encoding="utf-8") == "keep me"
    assert not (tmp_path / "cumulative.restore-tmp").exists()
