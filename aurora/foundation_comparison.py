"""Compare two Foundation Track runs fairly, even when their tokenizers differ.

The byte-v1 baseline predicts one byte per token. The modern candidate uses a
32,000-token SentencePiece vocabulary, so one token covers several bytes. Mean
loss per token is therefore NOT comparable between the two. Both are converted to
bits per byte of the same held-out text, which is.

Each run report is a JSON object with these fields:
    label                    short name for the run
    tokenizer                tokenizer name, for the record
    parameters               trainable parameter count
    mean_loss_nats           mean cross-entropy per token on the held-out text, in nats
    scored_tokens            number of tokens that loss was averaged over
    scored_bytes             UTF-8 bytes of the held-out text those tokens cover
    train_tokens_processed   tokens the run trained on in total
    train_bytes_processed    UTF-8 bytes of training text those tokens cover

Pure Python: no model execution and no PyTorch import.
"""
from __future__ import annotations

import math
from typing import Any

SCHEMA_VERSION = 1
MATCH_CRITERIA = ("compute", "data")
DEFAULT_TOLERANCE = 0.10

_REQUIRED_TEXT = ("label", "tokenizer")
_REQUIRED_NUMBERS = (
    "parameters",
    "mean_loss_nats",
    "scored_tokens",
    "scored_bytes",
    "train_tokens_processed",
    "train_bytes_processed",
)


class FoundationComparisonError(ValueError):
    """Raised when a run report is incomplete or its numbers are not usable."""


def validate_run_report(report: Any) -> dict[str, Any]:
    if not isinstance(report, dict):
        raise FoundationComparisonError("A run report must be a JSON object.")
    for key in _REQUIRED_TEXT:
        if not isinstance(report.get(key), str) or not report[key].strip():
            raise FoundationComparisonError(f"Run report field {key!r} must be a non-empty string.")
    for key in _REQUIRED_NUMBERS:
        value = report.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise FoundationComparisonError(f"Run report field {key!r} must be a finite number.")
        if key == "mean_loss_nats":
            if value < 0:
                raise FoundationComparisonError("mean_loss_nats cannot be negative.")
        elif value <= 0:
            raise FoundationComparisonError(f"Run report field {key!r} must be positive.")
    return report


def bits_per_byte(mean_loss_nats: float, scored_tokens: float, scored_bytes: float) -> float:
    """Total information the model needed for the held-out text, per byte of that text."""
    if scored_tokens <= 0 or scored_bytes <= 0:
        raise FoundationComparisonError("scored_tokens and scored_bytes must be positive.")
    return (mean_loss_nats * scored_tokens) / (math.log(2) * scored_bytes)


def estimated_training_flops(parameters: float, train_tokens_processed: float) -> float:
    """First-order dense-training estimate, 6 x parameters x tokens; not a measurement."""
    return 6.0 * parameters * train_tokens_processed


def _ratio(first: float, second: float) -> float:
    return first / second


def compare_runs(
    run_a: dict[str, Any],
    run_b: dict[str, Any],
    matched_on: str = "compute",
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Return bits-per-byte for both runs and whether the comparison is matched.

    matched_on="compute" requires estimated training FLOPs within the tolerance.
    matched_on="data" requires training bytes within the tolerance. Choose one
    before running; a byte model and a subword model cannot match both.
    """
    if matched_on not in MATCH_CRITERIA:
        raise FoundationComparisonError(f"matched_on must be one of {', '.join(MATCH_CRITERIA)}.")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise FoundationComparisonError("tolerance must be a non-negative finite number.")
    a = validate_run_report(run_a)
    b = validate_run_report(run_b)

    bpb_a = bits_per_byte(a["mean_loss_nats"], a["scored_tokens"], a["scored_bytes"])
    bpb_b = bits_per_byte(b["mean_loss_nats"], b["scored_tokens"], b["scored_bytes"])
    flops_a = estimated_training_flops(a["parameters"], a["train_tokens_processed"])
    flops_b = estimated_training_flops(b["parameters"], b["train_tokens_processed"])
    compute_ratio = _ratio(flops_a, flops_b)
    data_ratio = _ratio(a["train_bytes_processed"], b["train_bytes_processed"])
    chosen_ratio = compute_ratio if matched_on == "compute" else data_ratio
    spread = max(chosen_ratio, 1 / chosen_ratio) - 1
    matched = spread <= tolerance
    same_text = a["scored_bytes"] == b["scored_bytes"]

    warnings: list[str] = []
    if not matched:
        warnings.append(
            f"Runs are not matched on {matched_on}: ratio {chosen_ratio:.3f} exceeds tolerance {tolerance:.2f}."
        )
    if not same_text:
        warnings.append(
            "scored_bytes differ, so the runs were not evaluated on the same held-out text."
        )
    valid = matched and same_text

    lower = None
    if valid and bpb_a != bpb_b:
        lower = a["label"] if bpb_a < bpb_b else b["label"]
    return {
        "schema_version": SCHEMA_VERSION,
        "matched_on": matched_on,
        "tolerance": tolerance,
        "runs": {
            "a": {
                "label": a["label"],
                "tokenizer": a["tokenizer"],
                "bits_per_byte": bpb_a,
                "estimated_training_flops": flops_a,
                "train_bytes_processed": a["train_bytes_processed"],
            },
            "b": {
                "label": b["label"],
                "tokenizer": b["tokenizer"],
                "bits_per_byte": bpb_b,
                "estimated_training_flops": flops_b,
                "train_bytes_processed": b["train_bytes_processed"],
            },
        },
        "compute_ratio_a_over_b": compute_ratio,
        "data_bytes_ratio_a_over_b": data_ratio,
        "difference_bits_per_byte_a_minus_b": bpb_a - bpb_b,
        "relative_difference_percent": 100.0 * (bpb_a - bpb_b) / bpb_b,
        "same_heldout_text": same_text,
        "matched": matched,
        "valid_comparison": valid,
        "lower_bits_per_byte": lower,
        "warnings": warnings,
        "notes": [
            "Lower bits per byte is better.",
            "Token-level loss from different tokenizers is not comparable; bits per byte is used instead.",
            "One run per model; seed-to-seed variation is not measured. FLOPs use the 6ND estimate.",
        ],
    }
