import os

import pytest

from aurora.verification import check_arithmetic, extract_code, run_python_tests, safe_eval, verify_and_repair

pytestmark = pytest.mark.skipif(os.name != "posix", reason="sandbox limits are POSIX only")

TESTS = "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n"


def test_pass_and_fail():
    assert run_python_tests("def add(a, b):\n    return a + b\n", TESTS).passed
    bad = run_python_tests("def add(a, b):\n    return a - b\n", TESTS)
    assert not bad.passed and "AssertionError" in bad.stderr


def test_timeout_is_killed():
    result = run_python_tests("while True:\n    pass\n", "", timeout=1)
    assert result.timed_out and not result.passed


def test_secrets_in_environment_are_not_visible(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_" + "x" * 30)
    result = run_python_tests("import os\n", "assert os.environ.get('HF_TOKEN') is None\n")
    assert result.passed


def test_files_are_written_to_a_throwaway_directory():
    code = "open('leftover.txt', 'w').write('x')\n"
    assert run_python_tests(code, "").passed
    assert not os.path.exists("leftover.txt")


def test_memory_limit_stops_runaway_allocation():
    result = run_python_tests("x = bytearray(4 * 1024**3)\n", "", memory_mb=256)
    assert not result.passed


def test_extract_code_handles_fences_and_plain_text():
    assert extract_code("Here:\n```python\nx = 1\n```\nDone").strip() == "x = 1"
    assert extract_code("x = 2").strip() == "x = 2"


def test_repair_loop_feeds_the_failure_back():
    prompts = []
    answers = iter(["def add(a, b):\n    return a * b\n", "```python\ndef add(a, b):\n    return a + b\n```"])

    def generate(prompt):
        prompts.append(prompt)
        return next(answers)

    result = verify_and_repair(generate, "Write add(a, b).", TESTS)
    assert result.passed and len(result.attempts) == 2
    assert "AssertionError" in prompts[1] and "previous attempt failed" in prompts[1]


def test_repair_loop_gives_up_after_max_attempts():
    result = verify_and_repair(lambda _: "def add(a, b):\n    return 0\n", "Write add.", TESTS, max_attempts=2)
    assert not result.passed and len(result.attempts) == 2


def test_safe_eval_and_check_arithmetic():
    assert safe_eval("2 + 3 * (4 - 1)") == 11
    assert check_arithmetic("6 * 7", "42") and check_arithmetic("1/4", "0.25")
    assert not check_arithmetic("6 * 7", "43")
    for hostile in ("__import__('os').system('x')", "9 ** 999", "open('f')", "1 +"):
        assert not check_arithmetic(hostile, "0")
