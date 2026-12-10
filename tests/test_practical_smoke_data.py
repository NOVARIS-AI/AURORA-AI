from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "prepare_practical_smoke_data.py"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def generate(output: Path) -> None:
    subprocess.run(
        [sys.executable, str(BUILDER), "--output-dir", str(output)],
        check=True, cwd=ROOT, capture_output=True, text=True,
    )


def test_practical_smoke_builder_outputs_expected_scale_and_schema(tmp_path: Path) -> None:
    output = tmp_path / "smoke-data"
    generate(output)
    train = read_jsonl(output / "train.jsonl")
    validation = read_jsonl(output / "validation.jsonl")
    test = read_jsonl(output / "test.jsonl")
    tasks = read_jsonl(output / "eval_tasks.jsonl")
    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))

    assert (len(train), len(validation), len(test)) == (1000, 100, 100)
    assert len(tasks) == 200
    assert sum(task["category"] == "targeted" for task in tasks) == 100
    assert sum(task["category"] == "general" for task in tasks) == 100
    assert all(isinstance(record.get("messages"), list) for record in train + validation + test)
    assert all({"task_id", "category", "skill", "prompt", "reference", "match"} <= task.keys() for task in tasks)
    assert manifest["training_authorized"] is False
    assert manifest["not_a_capability_claim"] is True
    assert manifest["instruction_examples"] == 1200
    assert manifest["evaluation_tasks"] == 200
    assert len({record["messages"][1]["content"] for record in train + validation + test}) == 1200
    assert len({task["task_id"] for task in tasks}) == 200


def test_practical_smoke_builder_is_deterministic(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    generate(first)
    generate(second)
    for filename in ("train.jsonl", "validation.jsonl", "test.jsonl", "eval_tasks.jsonl", "dataset_manifest.json"):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()


def test_practical_smoke_eval_prompts_do_not_leak_into_any_split(tmp_path: Path) -> None:
    output = tmp_path / "smoke-data"
    generate(output)
    training_prompts = {
        record["messages"][1]["content"].strip().casefold()
        for split in ("train.jsonl", "validation.jsonl", "test.jsonl")
        for record in read_jsonl(output / split)
    }
    eval_prompts = {task["prompt"].strip().casefold() for task in read_jsonl(output / "eval_tasks.jsonl")}
    assert training_prompts.isdisjoint(eval_prompts)


def test_practical_notebook_fails_closed_without_explicit_dataset_authorization() -> None:
    notebook = json.loads((ROOT / "notebooks" / "aurora-practical-lora-kaggle.ipynb").read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"] if cell.get("id") == "practical-data")
    source = "".join(cell["source"])
    assert 'MANIFEST.get("training_authorized") is not True' in source
    assert "Refusing to train without provenance and authorization metadata" in source
    assert 'AUDIT.get("audit_status") != "passed"' in source
    assert 'AUDIT.get("training_authorized") is not True' in source
    assert "hash mismatch" in source
    assert "fingerprints this exact practical_corpus_audit.json report" in source


def test_practical_smoke_builder_covers_all_skills_and_provenance(tmp_path: Path) -> None:
    from collections import Counter
    import hashlib

    output = tmp_path / "smoke-data"
    generate(output)
    records = [
        record
        for split in ("train.jsonl", "validation.jsonl", "test.jsonl")
        for record in read_jsonl(output / split)
    ]
    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))

    skill_counts = Counter(record["metadata"]["skill"] for record in records)
    assert set(skill_counts) == set(manifest["skills"])
    assert all(count == 120 for count in skill_counts.values())
    assert all(record["metadata"]["training_authorized"] is False for record in records)
    assert all(record["metadata"]["origin"] == "project_authored_synthetic" for record in records)
    assert all(
        [message["role"] for message in record["messages"]] == ["system", "user", "assistant"]
        and all(message["content"].strip() for message in record["messages"])
        for record in records
    )

    for filename, expected_digest in manifest["sha256"].items():
        actual_digest = hashlib.sha256((output / filename).read_bytes()).hexdigest()
        assert actual_digest == expected_digest
