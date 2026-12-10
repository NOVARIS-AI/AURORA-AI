from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "prepare_practical_smoke_data.py"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_practical_smoke_builder_outputs_notebook_compatible_data(tmp_path: Path) -> None:
    output = tmp_path / "smoke-data"
    subprocess.run(
        [sys.executable, str(BUILDER), "--output-dir", str(output)],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )

    train = read_jsonl(output / "train.jsonl")
    validation = read_jsonl(output / "validation.jsonl")
    test = read_jsonl(output / "test.jsonl")
    tasks = read_jsonl(output / "eval_tasks.jsonl")
    manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))

    assert (len(train), len(validation), len(test)) == (160, 20, 20)
    assert len(tasks) == 60
    assert sum(task["category"] == "targeted" for task in tasks) == 30
    assert sum(task["category"] == "general" for task in tasks) == 30
    assert all(isinstance(row.get("messages"), list) for row in train + validation + test)
    assert all(
        {"task_id", "category", "prompt", "reference"} <= task.keys()
        for task in tasks
    )
    assert manifest["training_authorized"] is False
    assert manifest["instruction_examples"] == 200


def test_practical_smoke_builder_is_deterministic(tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    for output in (first, second):
        subprocess.run(
            [sys.executable, str(BUILDER), "--output-dir", str(output)],
            check=True,
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
    for filename in (
        "train.jsonl",
        "validation.jsonl",
        "test.jsonl",
        "eval_tasks.jsonl",
        "dataset_manifest.json",
    ):
        assert (first / filename).read_bytes() == (second / filename).read_bytes()


def test_practical_notebook_fails_closed_without_explicit_dataset_authorization() -> None:
    notebook = json.loads((ROOT / "notebooks" / "aurora-practical-lora-kaggle.ipynb").read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"] if cell.get("id") == "practical-data")
    source = "".join(cell["source"])
    assert 'MANIFEST.get("training_authorized") is not True' in source
    assert "Refusing to train without provenance and authorization metadata" in source
