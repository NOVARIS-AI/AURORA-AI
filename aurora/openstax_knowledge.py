"""Bounded full-text intake from explicitly CC BY 4.0 OpenStax book repositories.

Only curated books whose live GitHub repository metadata reports CC-BY-4.0
are fetched. The book README and LICENSE are rechecked at collection time. This is source-scope
triage, not legal advice or proof that every embedded third-party asset is
covered. Every record remains training-ineligible.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

UA = "AURORA-KnowledgeOcean/1.0 (https://github.com/NOVARIS-AI/AURORA-AI)"
BOOKS = (
    {
        "repository": "openstax/osbooks-physics",
        "title": "Physics",
        "online_url": "https://openstax.org/details/books/physics",
        "language": "en",
        "subject_domains": ["physics", "physical_sciences", "science"],
    },
    {
        "repository": "openstax/osbooks-makroekonomia",
        "title": "Makroekonomia - Podstawy",
        "online_url": "https://openstax.org/details/books/makroekonomia-podstawy",
        "language": "pl",
        "subject_domains": ["economics", "social_sciences"],
    },
    {
        "repository": "openstax/osbooks-psychologia",
        "title": "Psychologia",
        "online_url": "https://openstax.org/details/books/psychologia",
        "language": "pl",
        "subject_domains": ["psychology", "social_sciences"],
    },
)
EXPECTED_SPDX = "CC-BY-4.0"
MAX_FILE_BYTES = 150_000
MAX_TOTAL_BYTES = 3_000_000


def _github_json(url: str) -> dict[str, Any]:
    request = Request(url, headers={"User-Agent": UA, "Accept": "application/vnd.github+json"})
    with urlopen(request, timeout=30) as response:
        raw = response.read(5_000_001)
    if len(raw) > 5_000_000:
        raise ValueError("GitHub API response exceeded 5 MB cap")
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Unexpected GitHub API response")
    return data


def _raw_text(url: str) -> str:
    request = Request(url, headers={"User-Agent": UA, "Accept": "application/xml,text/plain"})
    with urlopen(request, timeout=30) as response:
        raw = response.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise ValueError("CNXML file exceeded 150 KB cap")
    return raw.decode("utf-8")


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _extract_cnxml(raw: str) -> tuple[str, str]:
    upper = raw[:4096].upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        raise ValueError("DOCTYPE and ENTITY declarations are not accepted")
    root = ET.fromstring(raw)
    title = ""
    for node in root.iter():
        if _local_name(node.tag) == "title":
            candidate = " ".join("".join(node.itertext()).split())
            if candidate:
                title = candidate
                break
    content_nodes = [node for node in root.iter() if _local_name(node.tag) == "content"]
    selected = content_nodes or [root]
    body_parts = []
    for node in selected:
        value = " ".join("".join(node.itertext()).split())
        if value:
            body_parts.append(value)
    body = "\n\n".join(body_parts)
    if not body:
        raise ValueError("CNXML document contained no readable text")
    combined = "\n".join(part for part in (title, body) if part)
    return title or "Untitled module", combined


def collect_openstax_textbooks(
    output_dir: str | Path, *, per_book: int = 10, start_index: int = 0
) -> dict[str, Any]:
    if not 1 <= per_book <= 20:
        raise ValueError("per_book must be between 1 and 20")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    book_reports: list[dict[str, Any]] = []
    total_bytes = 0

    for book in BOOKS:
        repository = book["repository"]
        try:
            metadata = _github_json(f"https://api.github.com/repos/{repository}")
            license_info = metadata.get("license") or {}
            spdx = license_info.get("spdx_id") if isinstance(license_info, dict) else None
            if spdx != EXPECTED_SPDX:
                book_reports.append({
                    "repository": repository,
                    "status": "skipped_license_not_exact_cc_by_4",
                    "spdx_id": spdx,
                    "records": 0,
                })
                continue
            branch = metadata.get("default_branch")
            if not isinstance(branch, str) or not re.fullmatch(r"[A-Za-z0-9._/-]{1,100}", branch):
                raise ValueError("missing or invalid default branch")

            readme = _raw_text(
                f"https://raw.githubusercontent.com/{repository}/{quote(branch, safe='/')}/README.md"
            )
            license_text = _raw_text(
                f"https://raw.githubusercontent.com/{repository}/{quote(branch, safe='/')}/LICENSE"
            )
            readme_lower = readme.casefold()
            license_header = license_text.lstrip().splitlines()[0].casefold() if license_text.strip() else ""
            book_declares_cc_by = (
                ("cc by" in readme_lower or "creative commons attribution" in readme_lower)
                and "noncommercial" not in readme_lower
                and "sharealike" not in readme_lower
            )
            license_is_cc_by = (
                license_header.startswith("attribution 4.0 international")
                and "attribution-noncommercial-sharealike" not in license_header
                and "creative commons attribution 4.0 international public license" in license_text.casefold()
            )
            if not book_declares_cc_by or not license_is_cc_by:
                book_reports.append({
                    "repository": repository,
                    "status": "skipped_book_level_license_notice_not_exact_cc_by_4",
                    "spdx_id": spdx,
                    "records": 0,
                })
                continue

            tree_url = (
                f"https://api.github.com/repos/{repository}/git/trees/"
                f"{quote(branch, safe='/')}?recursive=1"
            )
            tree = _github_json(tree_url)
            if tree.get("truncated"):
                raise ValueError("repository tree was truncated; refusing incomplete inventory")
            tree_sha = tree.get("sha")
            items = tree.get("tree", [])
            modules = sorted(
                [
                    item for item in items
                    if isinstance(item, dict)
                    and item.get("type") == "blob"
                    and isinstance(item.get("path"), str)
                    and re.fullmatch(r"modules/[^/]+/index\.cnxml", item["path"])
                    and isinstance(item.get("size"), int)
                    and 200 <= item["size"] <= MAX_FILE_BYTES
                ],
                key=lambda item: item["path"],
            )
            if modules:
                offset = start_index % len(modules)
                modules = modules[offset:] + modules[:offset]
            modules = modules[:per_book]
            accepted = 0
            book_bytes = 0

            for item in modules:
                if total_bytes >= MAX_TOTAL_BYTES:
                    break
                path = item["path"]
                try:
                    raw = _raw_text(
                        f"https://raw.githubusercontent.com/{repository}/{quote(branch, safe='/')}/{quote(path, safe='/')}"
                    )
                    title, content = _extract_cnxml(raw)
                    encoded = content.encode("utf-8")
                    if len(encoded) < 200 or len(encoded) > MAX_FILE_BYTES:
                        continue
                    if total_bytes + len(encoded) > MAX_TOTAL_BYTES:
                        continue
                    digest = hashlib.sha256(encoded).hexdigest()
                    module_id = path.split("/")[1]
                    rows.append({
                        "schema_version": 1,
                        "provider": "openstax_cc_by_textbooks",
                        "source": "OpenStax",
                        "source_id": f"openstax:{repository}:{tree_sha}:{module_id}",
                        "title": title,
                        "book_title": book["title"],
                        "source_url": f"https://github.com/{repository}/blob/{branch}/{path}",
                        "canonical_book_url": book["online_url"],
                        "content": content,
                        "content_sha256": digest,
                        "repository": repository,
                        "repository_tree_sha": tree_sha,
                        "repository_path": path,
                        "language": book["language"],
                        "subject_domains": book["subject_domains"],
                        "license": EXPECTED_SPDX,
                        "license_url": "https://creativecommons.org/licenses/by/4.0/",
                        "attribution": f"OpenStax, {book['title']}, Rice University; see canonical book page for contributors",
                        "rights_status": "book_and_repository_cc_by_4_identified_third_party_exceptions_and_training_scope_still_require_review",
                        "privacy_status": "automated_pattern_screen_pending_candidate_pack",
                        "truth_status": "unverified",
                        "quality_status": "unknown",
                        "safety_status": "unknown",
                        "content_format": "CNXML_extracted_text",
                        "metadata_only": False,
                        "full_text_fetched": True,
                        "training_status": "not_assessed_not_approved",
                        "training_approved": False,
                    })
                    total_bytes += len(encoded)
                    book_bytes += len(encoded)
                    accepted += 1
                except Exception as exc:
                    errors.append({"repository": repository, "path": path, "error": str(exc)[:240]})
                time.sleep(0.1)

            book_reports.append({
                "repository": repository,
                "book_title": book["title"],
                "status": "collected" if accepted else "no_eligible_modules_collected",
                "spdx_id": spdx,
                "tree_sha": tree_sha,
                "records": accepted,
                "bytes": book_bytes,
            })
        except Exception as exc:
            errors.append({"repository": repository, "error": str(exc)[:300]})
        time.sleep(0.2)

    output_path = out / "openstax-textbooks.jsonl"
    output_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    report = {
        "provider": "openstax_cc_by_textbooks",
        "books": book_reports,
        "records": len(rows),
        "bytes": total_bytes,
        "errors": errors,
        "full_text_fetched": True,
        "training_approved": False,
        "note": (
            "Only repositories reporting exact CC-BY-4.0 are fetched. README and LICENSE "
            "book-level declarations were checked during source research; this run rechecks "
            "repository SPDX metadata. Third-party exclusions, attribution completeness, "
            "privacy, and model-training scope still require separate review."
        ),
    }
    (out / "openstax-textbooks-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
