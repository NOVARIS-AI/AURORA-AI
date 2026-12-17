"""SQLite experience memory: verified solutions, retrieved for similar problems (roadmap phase 1).

Only solutions that passed an automatic check are stored, secrets are refused, and every entry
can be deleted. Retrieval is BM25 over word tokens in pure Python, which is enough for the
few thousand entries a free-tier deployment will hold.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
MAX_CHARS = 8000
_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    "a an the of to in on for and or is are was be do does how i me my you it this that with what which "
    "can".split()
)
_SECRET_RE = re.compile(
    r"(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}"
    r"|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----)"
)


class MemoryRefused(ValueError):
    """Raised when an entry must not be stored."""


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def _digest(problem: str) -> str:
    return hashlib.sha256(" ".join(_tokens(problem)).encode("utf-8")).hexdigest()


class ExperienceMemory:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS experiences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                digest TEXT NOT NULL UNIQUE,
                created_at REAL NOT NULL,
                kind TEXT NOT NULL,
                problem TEXT NOT NULL,
                solution TEXT NOT NULL,
                verifier TEXT NOT NULL,
                uses INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        self.db.commit()

    def add(self, problem: str, solution: str, *, kind: str, verifier: str, verified: bool) -> int:
        """Store a verified solution and return its id. Re-adding the same problem returns the old id."""
        if not verified:
            raise MemoryRefused("Only solutions that passed a check are stored.")
        if not verifier.strip() or not kind.strip():
            raise MemoryRefused("kind and verifier must be non-empty.")
        if not problem.strip() or not solution.strip():
            raise MemoryRefused("problem and solution must be non-empty.")
        if len(problem) > MAX_CHARS or len(solution) > MAX_CHARS:
            raise MemoryRefused(f"Entries longer than {MAX_CHARS} characters are not stored.")
        if _SECRET_RE.search(problem) or _SECRET_RE.search(solution):
            raise MemoryRefused("The entry looks like it contains a secret, so it was not stored.")
        digest = _digest(problem)
        row = self.db.execute("SELECT id FROM experiences WHERE digest = ?", (digest,)).fetchone()
        if row:
            return int(row[0])
        cursor = self.db.execute(
            "INSERT INTO experiences (digest, created_at, kind, problem, solution, verifier) VALUES (?,?,?,?,?,?)",
            (digest, time.time(), kind, problem, solution, verifier),
        )
        self.db.commit()
        return int(cursor.lastrowid)

    def search(self, query: str, *, k: int = 3, kind: str | None = None, min_score: float = 0.0) -> list[dict[str, Any]]:
        """Return up to k stored experiences ranked by BM25, best first. Needs at least one shared word."""
        terms = _tokens(query)
        sql = "SELECT id, kind, problem, solution, verifier, uses FROM experiences"
        rows = self.db.execute(sql + (" WHERE kind = ?" if kind else ""), (kind,) if kind else ()).fetchall()
        if not terms or not rows:
            return []
        docs = [Counter(_tokens(row[2])) for row in rows]
        lengths = [sum(d.values()) for d in docs]
        average = sum(lengths) / len(lengths) or 1.0
        scored = []
        for row, doc, length in zip(rows, docs, lengths):
            score = 0.0
            for term in set(terms):
                frequency = doc.get(term, 0)
                if not frequency:
                    continue
                containing = sum(1 for d in docs if term in d)
                idf = math.log(1 + (len(docs) - containing + 0.5) / (containing + 0.5))
                score += idf * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * length / average))
            if score > min_score:
                scored.append((score, row))
        scored.sort(key=lambda item: (-item[0], item[1][0]))
        hits = [
            {"id": r[0], "kind": r[1], "problem": r[2], "solution": r[3], "verifier": r[4], "score": round(s, 4)}
            for s, r in scored[:k]
        ]
        for hit in hits:
            self.db.execute("UPDATE experiences SET uses = uses + 1 WHERE id = ?", (hit["id"],))
        self.db.commit()
        return hits

    def forget(self, experience_id: int) -> bool:
        deleted = self.db.execute("DELETE FROM experiences WHERE id = ?", (experience_id,)).rowcount
        self.db.commit()
        return bool(deleted)

    def count(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM experiences").fetchone()[0])

    def export_jsonl(self, path: str | Path) -> int:
        rows = self.db.execute(
            "SELECT id, kind, problem, solution, verifier, uses FROM experiences ORDER BY id"
        ).fetchall()
        keys = ("id", "kind", "problem", "solution", "verifier", "uses")
        Path(path).write_text("".join(json.dumps(dict(zip(keys, r))) + "\n" for r in rows), encoding="utf-8")
        return len(rows)

    def close(self) -> None:
        self.db.close()
