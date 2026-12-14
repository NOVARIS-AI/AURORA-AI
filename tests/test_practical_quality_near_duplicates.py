from __future__ import annotations

from aurora.practical_quality import _near_duplicate_prompts


def row(prompt: str) -> dict:
    return {"messages": [{"role": "user", "content": prompt}]}


def test_near_duplicate_prompt_detector_finds_close_cross_split_prompts() -> None:
    result = _near_duplicate_prompts({
        "train.jsonl": [row("Explain how photosynthesis works in green plants during daylight")],
        "validation.jsonl": [row("Explain how photosynthesis works in green plants during daylight today")],
        "test.jsonl": [],
    })
    assert result["match_count"] == 1
    assert result["cross_split_match_count"] == 1
    assert result["matches"][0]["jaccard_similarity"] >= 0.85
    assert "Explain how photosynthesis works" not in str(result)


def test_near_duplicate_prompt_detector_ignores_unrelated_and_exact_prompts() -> None:
    result = _near_duplicate_prompts({
        "train.jsonl": [row("Explain photosynthesis in green plants")],
        "validation.jsonl": [row("Explain photosynthesis in green plants")],
        "test.jsonl": [row("Describe a database indexing strategy")],
    })
    assert result["match_count"] == 0


def test_near_duplicate_candidate_cap_is_reported() -> None:
    repeated = [row(f"Explain the shared subject clearly today item {index}") for index in range(30)]
    result = _near_duplicate_prompts({
        "train.jsonl": repeated,
        "validation.jsonl": [],
        "test.jsonl": [],
    }, max_candidates=5)
    assert result["candidate_search_truncated"] is True
