"""Verification loop: run generated code against tests, check arithmetic, repair on failure (phase 1).

Best-effort sandbox only: a subprocess with a cleared environment, a temporary working
directory, a wall-clock timeout and CPU, memory and file-size limits. It is NOT a security
boundary and has no network isolation. Run it in a disposable environment (a Kaggle session
or CI runner), never on a machine that holds anything you cannot lose.
"""

from __future__ import annotations

import ast
import operator
import os
import re
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

try:  # POSIX only
    import resource
except ImportError:  # pragma: no cover
    resource = None  # type: ignore[assignment]

MAX_OUTPUT = 4000
_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class VerifyResult:
    passed: bool
    returncode: int | None
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


@dataclass
class RepairResult:
    passed: bool
    code: str
    attempts: list[VerifyResult] = field(default_factory=list)


def extract_code(model_output: str) -> str:
    """Return the first fenced Python block, or the whole output when there is no fence."""
    match = _FENCE_RE.search(model_output)
    return (match.group(1) if match else model_output).strip("\n") + "\n"


def _limit_resources(cpu_seconds: int, memory_bytes: int) -> Callable[[], None]:
    def apply() -> None:
        if resource is None:
            return
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, 1_000_000))
    return apply


def run_python_tests(code: str, tests: str, *, timeout: float = 5.0, memory_mb: int = 1024) -> VerifyResult:
    """Run `code` then `tests` in one fresh interpreter. Passes when the process exits with status 0."""
    with tempfile.TemporaryDirectory(prefix="aurora-verify-") as work:
        script = Path(work) / "check.py"
        script.write_text(code + "\n\n" + tests + "\n", encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "LC_ALL": "C.UTF-8"}
        process = subprocess.Popen(
            [sys.executable, "-I", str(script)], cwd=work, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
            preexec_fn=_limit_resources(max(1, int(timeout) + 1), memory_mb * 1024 * 1024) if resource else None,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout)
            return VerifyResult(process.returncode == 0, process.returncode, stdout[-MAX_OUTPUT:], stderr[-MAX_OUTPUT:])
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
            return VerifyResult(False, None, (stdout or "")[-MAX_OUTPUT:], (stderr or "")[-MAX_OUTPUT:], timed_out=True)


def verify_and_repair(
    generate: Callable[[str], str], task: str, tests: str, *, max_attempts: int = 3, timeout: float = 5.0,
) -> RepairResult:
    """Ask `generate` for code, run the tests, and feed failures back until they pass or attempts run out."""
    prompt, result = task, RepairResult(False, "")
    for _ in range(max_attempts):
        code = extract_code(generate(prompt))
        outcome = run_python_tests(code, tests, timeout=timeout)
        result.attempts.append(outcome)
        result.code = code
        if outcome.passed:
            result.passed = True
            return result
        reason = "it ran out of time" if outcome.timed_out else (outcome.stderr or outcome.stdout).strip()
        prompt = (f"{task}\n\nYour previous attempt failed because: {reason[-1500:]}\n\n"
                  f"Previous code:\n```python\n{code}```\nFix it and return the full corrected code.")
    return result


_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def safe_eval(expression: str) -> float:
    """Evaluate plain arithmetic (numbers, + - * / // % ** and brackets) and nothing else."""
    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large.")
            return _OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](walk(node.operand))
        raise ValueError("Only plain arithmetic is allowed.")
    if len(expression) > 200:
        raise ValueError("Expression too long.")
    return walk(ast.parse(expression.strip(), mode="eval"))


def check_arithmetic(expression: str, claimed: str, *, tolerance: float = 1e-9) -> bool:
    """True when the claimed number equals the value of the expression."""
    try:
        return abs(safe_eval(expression) - float(claimed.strip().replace(",", ""))) <= tolerance
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return False
