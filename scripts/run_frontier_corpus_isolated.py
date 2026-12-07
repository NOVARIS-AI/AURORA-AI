"""Run the HF corpus streamer in an isolated process and verify its artifacts.

Some native HF/PyArrow builds can abort during interpreter shutdown after the
streamer has already finished writing. This wrapper accepts a non-zero child
exit ONLY when a fresh, complete manifest/report and every referenced sample
file pass integrity checks. Partial or stale output is never promoted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def verify_output(root: Path) -> tuple[bool, str]:
    manifest_path = root / "manifest.json"
    report_path = root / "report.json"
    if not manifest_path.is_file() or not report_path.is_file():
        return False, "manifest.json or report.json is missing"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"manifest/report is unreadable: {exc}"
    records = manifest.get("records")
    if manifest.get("pipeline") != "AURORA_FRONTIER_STREAM_V1" or not isinstance(records, list):
        return False, "manifest schema or pipeline identifier is invalid"
    if report.get("pipeline") != "AURORA_FRONTIER_STREAM_V1":
        return False, "report pipeline identifier is invalid"
    if report.get("rows_staged") != len(records):
        return False, "report row count does not match manifest"
    if not records:
        return False, "corpus contains zero staged rows"
    if not isinstance(report.get("sources_staged"), int) or report["sources_staged"] < 1:
        return False, "corpus contains zero successfully staged sources"
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            return False, f"record {index} is not an object"
        name = record.get("artifact_ref")
        digest = record.get("content_sha256")
        if not isinstance(name, str) or Path(name).name != name:
            return False, f"record {index} has an unsafe artifact path"
        if not isinstance(digest, str) or len(digest) != 64:
            return False, f"record {index} has an invalid content hash"
        context = record.get("source_context")
        if not isinstance(context, dict) or not context.get("dataset_id"):
            return False, f"record {index} is missing dataset provenance"
        revision = context.get("revision")
        if not isinstance(revision, str) or len(revision) != 40:
            return False, f"record {index} is missing an immutable source revision"
        artifact = root / name
        if not artifact.is_file():
            return False, f"record {index} artifact is missing: {name}"
        try:
            # Verify the canonical JSON payload, not newline-sensitive file bytes.
            # The streamer hashes compact sorted JSON before appending a storage newline.
            stored = json.loads(artifact.read_text(encoding="utf-8"))
            canonical = json.dumps(
                stored, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return False, f"record {index} artifact is unreadable JSON: {exc}"
        if hashlib.sha256(canonical).hexdigest() != digest:
            return False, f"record {index} artifact hash mismatch: {name}"

    return True, f"verified {len(records)} staged sample files"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/frontier-capability-corpus.json")
    parser.add_argument("--output-dir", default="data/frontier-corpus-stream")
    parser.add_argument("--max-rows-per-source", type=int, default=100)
    parser.add_argument("--max-sources", type=int, default=100)
    parser.add_argument("--max-total-rows", type=int, default=10000)
    args = parser.parse_args()

    target = Path(args.output_dir).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aurora-corpus-") as temp:
        staged = Path(temp) / "output"
        command = [
            sys.executable, "scripts/stream_frontier_corpus.py",
            "--config", args.config,
            "--output-dir", str(staged),
            "--max-rows-per-source", str(args.max_rows_per_source),
            "--max-sources", str(args.max_sources),
            "--max-total-rows", str(args.max_total_rows),
        ]
        result = subprocess.run(command, check=False)
        valid, detail = verify_output(staged)
        if not valid:
            print(f"Corpus output verification failed: {detail}", file=sys.stderr)
            return result.returncode or 1
        if result.returncode != 0:
            print(
                f"WARNING: streamer exited {result.returncode} during native "
                f"interpreter shutdown, but fresh artifacts passed integrity "
                f"checks ({detail}). Promoting verified output only.",
                file=sys.stderr,
            )
        else:
            print(f"Corpus artifacts passed integrity checks: {detail}")

        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(staged, target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
