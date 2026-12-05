"""Create editable AAIA evidence-review candidates from a Knowledge Ocean crawl manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="crawl-manifest.json from the crawler")
    parser.add_argument("--output", default="data/knowledge-ocean/aaia-candidates.json")
    args = parser.parse_args()
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    candidates = []
    for index, item in enumerate(manifest.get("documents", []), 1):
        source_path = Path(item["staged_text_path"])
        if not source_path.is_absolute():
            source_path = manifest_path.parent / source_path
        raw = source_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        # Crawler hashes the extracted text without its final newline. The staged
        # file includes one newline, so bind AAIA to the exact staged file bytes.
        if digest != hashlib.sha256((source_path.read_text(encoding="utf-8").rstrip("\\n")).encode("utf-8")).hexdigest():
            raise ValueError(f"Staged page changed while preparing AAIA review: {source_path}")
        url = item["url"]
        candidates.append({
            "candidate_id": f"ocean-page-{digest[:20]}",
            "kind": "knowledge_candidate",
            "evidence": {
                "source_and_version": f"{url} (fetched {item.get('fetched_at', 'timestamp unavailable')})",
                "content_sha256": digest,
                "provenance": f"Public web page captured by AURORA crawler from {url}; title={item.get('title', '')!r}",
                "permission_basis": "PENDING: document the exact site licence/terms and permission basis for this intended use",
                "privacy_review": "pending",
                "safety_review": "pending",
                "quality_review": "pending",
                "human_review": "pending",
                "evaluation_plan": "PENDING: describe independent checks planned for this source",
            },
            "source_url": url,
            "staged_text_path": str(source_path),
            "review_instruction": "Complete every evidence field honestly. Do not mark a check passed unless a human has actually performed it.",
        })
    payload = {
        "schema_version": 1,
        "source_manifest": str(manifest_path),
        "candidate_count": len(candidates),
        "note": "All candidates start pending. This file is a review worksheet, not approval.",
        "candidates": candidates,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    print(f"AAIA review candidates: {len(candidates)}")
    print(f"Review worksheet: {output}")
    print("All candidates remain pending until evidence is completed and AAIA is run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
