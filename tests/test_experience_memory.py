import json

import pytest

from aurora.experience_memory import ExperienceMemory, MemoryRefused


@pytest.fixture
def memory():
    store = ExperienceMemory()
    yield store
    store.close()


def _add(memory, problem, solution="42", kind="maths"):
    return memory.add(problem, solution, kind=kind, verifier="unit-check", verified=True)


def test_refuses_unverified_empty_oversized_and_secrets(memory):
    with pytest.raises(MemoryRefused):
        memory.add("p", "s", kind="maths", verifier="x", verified=False)
    with pytest.raises(MemoryRefused):
        _add(memory, "  ", "s")
    with pytest.raises(MemoryRefused):
        _add(memory, "p" * 9000)
    with pytest.raises(MemoryRefused):
        _add(memory, "use the token", "hf_" + "a" * 30)
    assert memory.count() == 0


def test_dedupes_the_same_problem(memory):
    first = _add(memory, "What is 6 times 7?")
    assert _add(memory, "what is 6 TIMES 7") == first
    assert memory.count() == 1


def test_search_ranks_similar_problem_first(memory):
    _add(memory, "Sort a list of integers in Python without using sorted", "use list.sort()", kind="code")
    _add(memory, "What is the greatest common divisor of two numbers", "use math.gcd", kind="maths")
    _add(memory, "Reverse a string in Python", "s[::-1]", kind="code")
    hits = memory.search("how do I reverse a python string", k=2)
    assert hits[0]["solution"] == "s[::-1]"
    assert memory.search("quantum chromodynamics lattice") == []
    assert [h["kind"] for h in memory.search("python", kind="code")] == ["code", "code"]


def test_forget_and_export(memory, tmp_path):
    keep, drop = _add(memory, "alpha problem one"), _add(memory, "beta problem two")
    assert memory.forget(drop) and not memory.forget(drop)
    out = tmp_path / "memory.jsonl"
    assert memory.export_jsonl(out) == 1
    assert json.loads(out.read_text())["id"] == keep


def test_persists_on_disk(tmp_path):
    path = tmp_path / "sub" / "memory.sqlite"
    first = ExperienceMemory(path)
    _add(first, "persistent problem text")
    first.close()
    second = ExperienceMemory(path)
    assert second.count() == 1
    second.close()
