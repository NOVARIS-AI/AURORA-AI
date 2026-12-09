import math

import pytest

from aurora.foundation_comparison import (
    FoundationComparisonError,
    bits_per_byte,
    compare_runs,
    estimated_training_flops,
    validate_run_report,
)


def _run(label, tokenizer, parameters, loss, scored_tokens, scored_bytes, train_tokens, train_bytes):
    return {
        "label": label,
        "tokenizer": tokenizer,
        "parameters": parameters,
        "mean_loss_nats": loss,
        "scored_tokens": scored_tokens,
        "scored_bytes": scored_bytes,
        "train_tokens_processed": train_tokens,
        "train_bytes_processed": train_bytes,
    }


def test_bits_per_byte_known_values():
    # ln 2 nats per token is exactly 1 bit per token.
    assert bits_per_byte(math.log(2), 100, 100) == pytest.approx(1.0)
    # The same 1 bit per token spread over 4 bytes per token is 0.25 bits per byte.
    assert bits_per_byte(math.log(2), 25, 100) == pytest.approx(0.25)
    with pytest.raises(FoundationComparisonError):
        bits_per_byte(1.0, 0, 100)
    with pytest.raises(FoundationComparisonError):
        bits_per_byte(1.0, 100, 0)


def test_per_token_loss_would_mislead_but_bits_per_byte_does_not():
    # The subword model has the higher per-token loss but covers 4 bytes per token.
    byte_model = _run("byte", "byte-v1", 70_000_000, 1.8, 1000, 1000, 100, 100)
    subword = _run("modern", "sentencepiece-32k", 70_000_000, 3.2, 250, 1000, 25, 100)
    report = compare_runs(byte_model, subword, matched_on="compute")
    assert byte_model["mean_loss_nats"] < subword["mean_loss_nats"]
    assert report["runs"]["b"]["bits_per_byte"] < report["runs"]["a"]["bits_per_byte"]


def test_estimated_flops_is_six_n_d():
    assert estimated_training_flops(10, 20) == 1200


def test_matched_comparison_names_the_lower_run():
    a = _run("byte-v1", "byte-v1", 70_405_120, 1.40, 1000, 1000, 1_000_000, 1_000_000)
    b = _run("modern", "sentencepiece-32k", 67_127_808, 3.00, 250, 1000, 1_050_000, 4_200_000)
    report = compare_runs(a, b, matched_on="compute", tolerance=0.10)
    assert report["matched"] and report["same_heldout_text"] and report["valid_comparison"]
    assert report["lower_bits_per_byte"] == "modern"
    assert report["difference_bits_per_byte_a_minus_b"] > 0
    assert report["warnings"] == []


def test_unmatched_compute_gives_no_winner():
    a = _run("byte-v1", "byte-v1", 70_000_000, 1.4, 1000, 1000, 1_000_000, 1_000_000)
    b = _run("modern", "sentencepiece-32k", 67_000_000, 1.0, 250, 1000, 4_000_000, 4_000_000)
    report = compare_runs(a, b, matched_on="compute")
    assert not report["matched"] and not report["valid_comparison"]
    assert report["lower_bits_per_byte"] is None
    assert any("not matched on compute" in warning for warning in report["warnings"])


def test_matching_on_data_uses_training_bytes():
    a = _run("byte-v1", "byte-v1", 70_000_000, 1.4, 1000, 1000, 4_000_000, 4_000_000)
    b = _run("modern", "sentencepiece-32k", 67_000_000, 3.0, 250, 1000, 1_000_000, 4_100_000)
    assert compare_runs(a, b, matched_on="data", tolerance=0.05)["matched"]
    assert not compare_runs(a, b, matched_on="compute", tolerance=0.05)["matched"]


def test_different_heldout_text_invalidates_the_comparison():
    a = _run("a", "byte-v1", 70_000_000, 1.4, 1000, 1000, 1_000_000, 1_000_000)
    b = _run("b", "byte-v1", 70_000_000, 1.3, 1000, 1200, 1_000_000, 1_000_000)
    report = compare_runs(a, b)
    assert report["matched"] and not report["same_heldout_text"]
    assert not report["valid_comparison"]
    assert any("same held-out text" in warning for warning in report["warnings"])


@pytest.mark.parametrize(
    "change",
    [
        {"label": ""},
        {"tokenizer": 5},
        {"parameters": 0},
        {"mean_loss_nats": -0.1},
        {"mean_loss_nats": float("nan")},
        {"scored_bytes": True},
        {"train_tokens_processed": "100"},
    ],
)
def test_validate_run_report_rejects_bad_fields(change):
    run = _run("a", "byte-v1", 70_000_000, 1.4, 1000, 1000, 1_000_000, 1_000_000)
    run.update(change)
    with pytest.raises(FoundationComparisonError):
        validate_run_report(run)


def test_missing_field_and_bad_options_are_rejected():
    run = _run("a", "byte-v1", 70_000_000, 1.4, 1000, 1000, 1_000_000, 1_000_000)
    del run["scored_tokens"]
    with pytest.raises(FoundationComparisonError):
        validate_run_report(run)
    good = _run("a", "byte-v1", 70_000_000, 1.4, 1000, 1000, 1_000_000, 1_000_000)
    with pytest.raises(FoundationComparisonError):
        compare_runs(good, good, matched_on="steps")
    with pytest.raises(FoundationComparisonError):
        compare_runs(good, good, tolerance=-1)
    with pytest.raises(FoundationComparisonError):
        validate_run_report([])
