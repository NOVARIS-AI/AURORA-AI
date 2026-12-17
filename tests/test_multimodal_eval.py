import json
import wave
from pathlib import Path

import pytest

from aurora.multimodal_eval import MODALITIES, generate_eval_set, load_eval_set, score_by_modality, task_fingerprints
from aurora.practical_eval import PracticalEvalError

pytest.importorskip("PIL")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("mm")
    manifest = generate_eval_set(root, per_modality=30, seed=7)
    return root, manifest


def test_counts_and_loading(built):
    root, manifest = built
    assert manifest["counts"] == {m: 30 for m in MODALITIES}
    assert manifest["training_authorized"] is False
    tasks = load_eval_set(root)
    assert len(tasks) == 180
    assert len({t["task_id"] for t in tasks}) == 180


def test_assets_are_valid_files(built):
    from PIL import Image
    root, _ = built
    for task in load_eval_set(root):
        if task["modality"] in ("image", "document"):
            with Image.open(root / task["input_path"]) as image:
                assert image.width > 10
        if task["modality"] == "audio":
            with wave.open(str(root / task["input_path"])) as handle:
                assert handle.getnframes() > 1000


def test_deterministic_and_split_isolated(built, tmp_path):
    root, manifest = built
    again = generate_eval_set(tmp_path / "a", per_modality=30, seed=7)
    assert again["sha256"] == manifest["sha256"]
    held_out = task_fingerprints(root)
    other = generate_eval_set(tmp_path / "b", per_modality=30, seed=7, split="train", exclude=held_out)
    assert other["split"] == "train"
    assert not held_out & task_fingerprints(tmp_path / "b")


def test_references_score_perfectly_and_wrong_answers_fail(built):
    root, _ = built
    rows = [json.loads(line) for line in (root / "tasks.jsonl").read_text().splitlines()]
    perfect = {r["task_id"]: r["reference"][0] for r in rows}
    report = score_by_modality(load_eval_set(root), perfect)
    assert all(v["accuracy"] == 1.0 for v in report.values())
    wrong = score_by_modality(load_eval_set(root), {r["task_id"]: "zzz" for r in rows})
    assert all(v["accuracy"] == 0.0 for v in wrong.values())


def test_validator_rejects_bad_sets(built, tmp_path):
    root, _ = built
    lines = (root / "tasks.jsonl").read_text().splitlines()
    for case in ("traversal", "missing", "short"):
        copy = tmp_path / case
        (copy / "assets").mkdir(parents=True)
        for name in (root / "assets").iterdir():
            (copy / "assets" / name.name).write_bytes(name.read_bytes())
        rows = [json.loads(line) for line in lines]
        if case == "traversal":
            next(r for r in rows if r["modality"] == "image")["input_path"] = "../tasks.jsonl"
        elif case == "missing":
            next(r for r in rows if r["modality"] == "audio")["input_path"] = "assets/nope.wav"
        else:
            rows = [r for r in rows if not (r["modality"] == "code" and r["task_id"].endswith("0"))]
        (copy / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with pytest.raises(PracticalEvalError):
            load_eval_set(copy)
