# Experience memory (roadmap phase 1)

`aurora/experience_memory.py` keeps verified solutions in SQLite and retrieves them for similar problems, so the system improves without retraining.

```python
from aurora.experience_memory import ExperienceMemory
memory = ExperienceMemory("data/experience.sqlite")
memory.add(problem, solution, kind="code", verifier="unit-tests", verified=True)
memory.search("reverse a python string", k=3, kind="code")
```

- **Verified only:** `add` raises `MemoryRefused` unless `verified=True`; the caller names the check in `verifier`.
- **Refused:** empty or oversized entries (8,000 characters) and anything that looks like a token or private key.
- **Dedupe:** the same problem, ignoring case, punctuation and common words, returns the existing id.
- **Control:** `forget(id)` deletes one entry; `export_jsonl` writes everything out.
- **Retrieval:** BM25 over words, pure Python. It needs a shared word, so unrelated queries return nothing.

Not covered yet: stored text may still hold personal data. Do not store user conversations here until they have passed the privacy gate.
