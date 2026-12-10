"""Restore and persist AURORA's cumulative Knowledge Ocean corpus on Hugging Face.

The target repository is created as private on first upload. Existing public
repositories are rejected so corpus candidates are not accidentally published.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path, PurePosixPath

CANDIDATE_MANIFEST = "candidate-pack/candidate-manifest.json"


def validate_candidate_pack(local_dir: str | Path) -> dict:
    root = Path(local_dir).resolve()
    pack_root = (root / "candidate-pack").resolve()
    manifest_path = pack_root / "candidate-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing cumulative candidate manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported candidate manifest schema")
    samples = manifest.get("samples")
    if not isinstance(samples, list):
        raise ValueError("Candidate manifest must contain a samples list")
    for sample in samples:
        if not isinstance(sample, dict):
            raise ValueError("Candidate manifest contains a non-object sample")
        for key in ("path", "provenance_path"):
            relative = sample.get(key)
            if not isinstance(relative, str) or not relative.strip() or "\\" in relative:
                raise ValueError(f"Candidate sample has invalid {key}")
            rel = PurePosixPath(relative)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe candidate path in manifest: {relative}")
            target = (pack_root / Path(*rel.parts)).resolve()
            if pack_root not in target.parents or not target.is_file():
                raise ValueError(f"Unsafe or missing candidate path in manifest: {relative}")
    return manifest


def restore(repo_id: str, token: str, local_dir: str | Path) -> str:
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.utils import RepositoryNotFoundError

    api = HfApi(token=token)
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    except RepositoryNotFoundError:
        return "No remote corpus snapshot exists yet; retaining the restored Actions cache."
    if not info.private:
        raise PermissionError("Refusing to restore from a public dataset repository; make it private.")
    # A repository that exists but has never received a corpus (for example one
    # just created) is a first run, not an error. Leave the local cache untouched.
    if CANDIDATE_MANIFEST not in api.list_repo_files(repo_id=repo_id, repo_type="dataset"):
        return "Remote repository holds no corpus snapshot yet; retaining the restored Actions cache."
    target = Path(local_dir).resolve()
    # Download and validate beside the target, then swap, so a failed or corrupt
    # download never destroys the existing local cache.
    staging = target.with_name(target.name + ".restore-tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            token=token,
            local_dir=str(staging),
            ignore_patterns=[".cache/**"],
        )
        validate_candidate_pack(staging)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if target.exists():
        shutil.rmtree(target)
    staging.replace(target)
    return f"Restored private corpus snapshot from {repo_id}."


def upload(repo_id: str, token: str, local_dir: str | Path) -> str:
    from huggingface_hub import HfApi

    root = Path(local_dir).resolve()
    validate_candidate_pack(root)
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    if not info.private:
        raise PermissionError("Refusing to upload corpus candidates to a public dataset repository.")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(root),
        commit_message="Update cumulative AURORA Knowledge Ocean corpus",
        ignore_patterns=[".cache/**"],
    )
    return f"Uploaded cumulative corpus to private dataset repository {repo_id}."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("restore", "upload"), required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--local-dir", required=True)
    args = parser.parse_args()
    if args.mode == "restore":
        message = restore(args.repo_id, args.token, args.local_dir)
    else:
        message = upload(args.repo_id, args.token, args.local_dir)
    print(message)


if __name__ == "__main__":
    main()
