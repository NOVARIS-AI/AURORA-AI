# Verification loop (roadmap phase 1)

`aurora/verification.py` checks a model's output before it is trusted.

```python
from aurora.verification import verify_and_repair, check_arithmetic
from aurora.experience_memory import ExperienceMemory

result = verify_and_repair(generate, "Write add(a, b).", "assert add(2, 3) == 5", max_attempts=3)
if result.passed:
    ExperienceMemory("data/experience.sqlite").add(
        "Write add(a, b).", result.code, kind="code", verifier="python-tests", verified=True)
check_arithmetic("6 * 7", "42")   # True
```

- `generate(prompt) -> text` is any model call. Fenced code is extracted automatically.
- On failure the error (or a timeout note) goes back into the prompt for the next attempt.
- `check_arithmetic` evaluates plain arithmetic only: numbers, operators and brackets. Names, calls and huge exponents are rejected.

## Sandbox limits

Each check runs in a fresh `python -I` process with a cleared environment (no tokens), a temporary working directory, a wall-clock timeout, and CPU, memory and file-size limits. It is best-effort, **not a security boundary**: there is no network isolation, and the code can read any file the process can. Run it only in a disposable environment such as a Kaggle session or CI, never on a machine you cannot afford to lose.
