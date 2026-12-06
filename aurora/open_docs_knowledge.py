"""Bounded intake of explanatory docs from curated, licence-labelled repositories.

Repository-level SPDX metadata is recorded, never treated as file-level legal
clearance. Every record remains training-ineligible pending exact-scope review.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

UA = "AURORA-KnowledgeOcean/1.0 (https://github.com/NOVARIS-AI/AURORA-AI)"
REPOSITORIES = (
    {"name": "python/cpython", "prefixes": ("Doc/",), "license_allow": {"PSF-2.0"}},
    {"name": "numpy/numpy", "prefixes": ("doc/",), "license_allow": {"BSD-3-Clause"}},
    {"name": "django/django", "prefixes": ("docs/",), "license_allow": {"BSD-3-Clause"}},
    {"name": "rust-lang/book", "prefixes": ("src/",), "license_allow": {"MIT"}},
    {"name": "scikit-learn/scikit-learn", "prefixes": ("doc/",), "license_allow": {"BSD-3-Clause"}},
    {"name": "pandas-dev/pandas", "prefixes": ("doc/",), "license_allow": {"BSD-3-Clause"}},
    {"name": "fastapi/fastapi", "prefixes": ("docs/",), "license_allow": {"MIT"}},
    {"name": "rust-lang/rust-by-example", "prefixes": ("src/",), "license_allow": {"Apache-2.0"}},
    {"name": "pytest-dev/pytest", "prefixes": ("doc/",), "license_allow": {"MIT"}},
    {"name": "pallets/flask", "prefixes": ("docs/",), "license_allow": {"BSD-3-Clause"}},
    {"name": "pydantic/pydantic", "prefixes": ("docs/",), "license_allow": {"MIT"}},
    {"name": "seaborn/seaborn", "prefixes": ("doc/",), "license_allow": {"BSD-3-Clause"}},
    {"name": "jupyter/notebook", "prefixes": ("docs/",), "license_allow": {"BSD-3-Clause"}},
    {"name": "scipy/scipy", "prefixes": ("doc/",), "license_allow": {"BSD-3-Clause"}},
)
MAX_FILE_BYTES = 100_000
MAX_TOTAL_BYTES = 3_000_000
EXTENSIONS = (".md", ".mdx", ".rst", ".txt")


def _github_json(url: str) -> dict[str, Any]:
    req = Request(url, headers={"User-Agent": UA, "Accept": "application/vnd.github+json"})
    with urlopen(req, timeout=30) as response:
        raw = response.read(5_000_001)
    if len(raw) > 5_000_000:
        raise ValueError("GitHub API response exceeded 5 MB cap")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Unexpected GitHub API response")
    return data


def _raw_text(url: str) -> str:
    req = Request(url, headers={"User-Agent": UA, "Accept": "text/plain"})
    with urlopen(req, timeout=30) as response:
        raw = response.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("documentation file exceeded 100 KB cap")
    return raw.decode("utf-8")


def _eligible_path(path: str, prefixes: tuple[str, ...]) -> bool:
    return path.startswith(prefixes) and path.lower().endswith(EXTENSIONS) and not any(
        part in {".github", "build", "generated", "vendor", "node_modules", "_static"}
        for part in path.split("/")
    )


def collect_open_docs(output_dir: str | Path, *, per_repository: int = 12, start_index: int = 0) -> dict[str, Any]:
    if not 1 <= per_repository <= 20:
        raise ValueError("per_repository must be between 1 and 20")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    repo_reports: list[dict[str, Any]] = []
    total_bytes = 0

    for spec in REPOSITORIES:
        repo = spec["name"]
        try:
            metadata = _github_json(f"https://api.github.com/repos/{repo}")
            license_info = metadata.get("license") or {}
            spdx = license_info.get("spdx_id") if isinstance(license_info, dict) else None
            if spdx not in spec["license_allow"]:
                repo_reports.append({"repository": repo, "status": "skipped_unapproved_or_unknown_repository_license", "spdx_id": spdx})
                continue
            branch = metadata.get("default_branch")
            if not isinstance(branch, str) or not re.fullmatch(r"[A-Za-z0-9._/-]{1,100}", branch):
                raise ValueError("missing or invalid default branch")
            tree = _github_json(f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1")
            if tree.get("truncated"):
                raise ValueError("repository tree was truncated; refusing incomplete path inventory")
            tree_sha = tree.get("sha")
            items = tree.get("tree", [])
            candidates = sorted([
                item for item in items
                if isinstance(item, dict)
                and item.get("type") == "blob"
                and isinstance(item.get("path"), str)
                and _eligible_path(item["path"], spec["prefixes"])
                and isinstance(item.get("size"), int)
                and 200 <= item["size"] <= MAX_FILE_BYTES
            ], key=lambda item: item["path"])
            if candidates:
                offset = start_index % len(candidates)
                candidates = candidates[offset:] + candidates[:offset]
            candidates = candidates[:per_repository]
            accepted = 0
            repo_bytes = 0
            for item in candidates:
                if total_bytes >= MAX_TOTAL_BYTES:
                    break
                path = item["path"]
                try:
                    content = _raw_text(f"https://raw.githubusercontent.com/{repo}/{branch}/{path}")
                    content = content.strip()
                    encoded = content.encode("utf-8")
                    if len(encoded) < 200 or len(encoded) > MAX_FILE_BYTES:
                        continue
                    if total_bytes + len(encoded) > MAX_TOTAL_BYTES:
                        continue
                    digest = hashlib.sha256(encoded).hexdigest()
                    source_id = f"github-doc:{repo}:{tree_sha}:{path}"
                    rows.append({
                        "schema_version": 1,
                        "provider": "github_open_docs",
                        "source": repo,
                        "source_id": source_id,
                        "title": Path(path).stem.replace("_", " "),
                        "source_url": f"https://github.com/{repo}/blob/{branch}/{path}",
                        "content": content,
                        "content_sha256": digest,
                        "repository": repo,
                        "repository_tree_sha": tree_sha,
                        "repository_path": path,
                        "license": spdx,
                        "license_url": f"https://github.com/{repo}/blob/{branch}/LICENSE",
                        "attribution": repo,
                        "rights_status": "repository_spdx_label_captured_file_level_and_scope_review_required",
                        "privacy_status": "automated_pattern_screen_pending_candidate_pack",
                        "truth_status": "unverified",
                        "quality_status": "unknown",
                        "safety_status": "unknown",
                        "metadata_only": False,
                        "full_text_fetched": True,
                        "training_status": "not_assessed_not_approved",
                        "training_approved": False,
                    })
                    total_bytes += len(encoded)
                    repo_bytes += len(encoded)
                    accepted += 1
                except Exception as exc:
                    errors.append({"repository": repo, "path": path, "error": str(exc)[:240]})
                time.sleep(0.1)
            repo_reports.append({"repository": repo, "status": "collected", "spdx_id": spdx, "tree_sha": tree_sha, "records": accepted, "bytes": repo_bytes})
        except Exception as exc:
            errors.append({"repository": repo, "error": str(exc)[:300]})
        time.sleep(0.2)

    path = out / "open-docs-knowledge.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    report = {
        "provider": "github_open_docs",
        "repositories": repo_reports,
        "records": len(rows),
        "bytes": total_bytes,
        "errors": errors,
        "full_text_fetched": True,
        "training_approved": False,
        "note": "Curated official documentation text only; repository SPDX labels do not establish file-level or model-training permission. All records remain rights, quality and safety pending. Candidate-pack intake performs local pattern-based privacy screening; a clean pattern scan is not a privacy guarantee."
    }
    (out / "open-docs-intake-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
