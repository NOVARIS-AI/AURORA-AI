"""Run the AURORA S1 builder in isolation and promote only verified artifacts.

Some native dataset/Arrow extensions abort during interpreter shutdown after
writing complete files. This wrapper validates the fresh output in the parent
process and only then promotes it to the requested destination.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

RECORD_SCHEMA = {"id", "lane", "modality", "text", "media_paths", "metadata"}


def verify_output(root: str | Path) -> tuple[bool, str]:
    root = Path(root)
    manifest_path = root / "aurora_s1_manifest.json"
    if not manifest_path.is_file():
        return False, "manifest is missing"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, f"manifest is unreadable: {exc}"
    if manifest.get("record_schema") != ["id", "lane", "modality", "text", "media_paths", "metadata"]:
        return False, "record schema does not match the six-field S1 contract"
    policy = manifest.get("policy", {})
    if policy.get("training_authorized") is not False or policy.get("training_started") is not False:
        return False, "manifest unexpectedly changes training authorization"
    lanes = manifest.get("lanes")
    if not isinstance(lanes, list) or manifest.get("capability_lane_count") != len(lanes):
        return False, "lane catalogue is missing or inconsistent"

    seen: set[str] = set()
    total = 0
    for lane in lanes:
        relative = lane.get("shard_path")
        if not relative:
            if lane.get("sample_count", 0):
                return False, f"lane {lane.get('lane')} has samples but no shard"
            continue
        shard = Path(relative)
        if shard.is_absolute() or ".." in shard.parts:
            return False, f"unsafe shard path: {relative}"
        path = root / shard
        if not path.is_file():
            return False, f"shard is missing: {relative}"
        count = 0
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    row: Any = json.loads(line)
                    if not isinstance(row, dict) or set(row) != RECORD_SCHEMA:
                        return False, f"invalid six-field record in {relative}:{line_number}"
                    if row.get("lane") != lane.get("lane"):
                        return False, f"lane mismatch in {relative}:{line_number}"
                    sample_id = row.get("id")
                    if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
                        return False, f"missing or duplicate sample id in {relative}:{line_number}"
                    seen.add(sample_id)
                    if not isinstance(row.get("text"), str) or not isinstance(row.get("media_paths"), list) or not isinstance(row.get("metadata"), dict):
                        return False, f"invalid record field types in {relative}:{line_number}"
                    count += 1
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return False, f"shard is unreadable: {relative}: {exc}"
        if count != lane.get("sample_count"):
            return False, f"sample count mismatch for {relative}: {count} != {lane.get('sample_count')}"
        total += count

    if total != manifest.get("total_samples"):
        return False, f"manifest total mismatch: {total} != {manifest.get('total_samples')}"
    if total < 1:
        return False, "builder produced no samples"
    return True, f"verified {total} samples across {sum(bool(x.get('shard_path')) for x in lanes)} shards"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="aurora_s1_corpus")
    parser.add_argument("--max-samples-per-source", type=int, default=50)
    parser.add_argument("--max-total-samples", type=int, default=200)
    args = parser.parse_args()
    if args.max_samples_per_source < 1 or args.max_total_samples < 1:
        parser.error("sample limits must be positive")

    target = Path(args.output_dir).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aurora-s1-") as temp:
        staged = Path(temp) / "output"
        command = [
            sys.executable, "scripts/build_aurora_s1.py",
            "--output-dir", str(staged),
            "--max-samples-per-source", str(args.max_samples_per_source),
            "--max-total-samples", str(args.max_total_samples),
        ]
        result = subprocess.run(command, check=False)
        valid, detail = verify_output(staged)
        if not valid:
            print(f"AURORA S1 output verification failed: {detail}", file=sys.stderr)
            return result.returncode or 1
        if result.returncode:
            print(
                f"WARNING: S1 builder exited {result.returncode} during native "
                f"interpreter shutdown; fresh output passed verification ({detail}). "
                "Promoting verified output only.",
                file=sys.stderr,
            )
        else:
            print(f"AURORA S1 artifacts passed integrity checks: {detail}")

        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(staged, target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
