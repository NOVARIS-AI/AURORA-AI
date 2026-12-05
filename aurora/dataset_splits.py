"""Leakage-resistant dataset split verification for AAIA-approved samples."""
from __future__ import annotations

from collections import defaultdict
from typing import Any


class DatasetSplitError(ValueError):
    """Raised when a dataset split is incomplete, inconsistent, or leaky."""


REQUIRED_SPLITS = {"train", "validation", "test"}


def validate_dataset_splits(
    records: list[dict[str, Any]],
    intake_report: dict[str, Any],
    split_assignments: list[dict[str, str]],
) -> dict[str, Any]:
    """Require every approved sample exactly once and isolate sources by split.

    The split manifest is an explicit list of {sample_id, split}. Sources, rather
    than just rows, are isolated so near-duplicate pages from one source cannot
    quietly appear in both training and held-out evaluation.
    """
    if not isinstance(records, list) or not isinstance(split_assignments, list):
        raise DatasetSplitError("records and split_assignments must be lists.")
    if not isinstance(intake_report, dict):
        raise DatasetSplitError("intake_report must be an object.")
    intake_results = intake_report.get("results")
    if not isinstance(intake_results, list):
        raise DatasetSplitError("intake report has no results list.")
    approved_ids = {
        item.get("sample_id")
        for item in intake_results
        if isinstance(item, dict)
        and item.get("status") == "aaia_approved_staged_for_modality_adapter"
        and isinstance(item.get("sample_id"), str)
    }
    record_by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise DatasetSplitError("Every dataset record must be an object.")
        sample_id = record.get("sample_id")
        source_id = record.get("source_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise DatasetSplitError("Every record needs a non-empty sample_id.")
        if sample_id in record_by_id:
            raise DatasetSplitError(f"Duplicate sample_id in dataset manifest: {sample_id}.")
        if not isinstance(source_id, str) or not source_id.strip():
            raise DatasetSplitError(f"Record {sample_id} needs a source_id for leakage checks.")
        record_by_id[sample_id] = record

    if set(record_by_id) != approved_ids:
        missing = sorted(approved_ids - set(record_by_id))
        unapproved = sorted(set(record_by_id) - approved_ids)
        raise DatasetSplitError(
            f"Dataset records must exactly match AAIA-approved intake IDs; missing={missing[:5]}, "
            f"not_approved_or_not_intaken={unapproved[:5]}."
        )

    assignment_by_id: dict[str, str] = {}
    for assignment in split_assignments:
        if not isinstance(assignment, dict):
            raise DatasetSplitError("Each split assignment must be an object.")
        sample_id, split = assignment.get("sample_id"), assignment.get("split")
        if sample_id not in record_by_id:
            raise DatasetSplitError(f"Split assignment references unknown sample_id {sample_id!r}.")
        if split not in REQUIRED_SPLITS:
            raise DatasetSplitError(f"split must be one of {sorted(REQUIRED_SPLITS)}.")
        if sample_id in assignment_by_id:
            raise DatasetSplitError(f"Sample {sample_id} has more than one split assignment.")
        assignment_by_id[sample_id] = split

    if set(assignment_by_id) != approved_ids:
        missing = sorted(approved_ids - set(assignment_by_id))
        raise DatasetSplitError(f"Every approved sample needs exactly one split assignment; missing={missing[:5]}.")

    source_splits: dict[str, set[str]] = defaultdict(set)
    split_counts = {split: 0 for split in REQUIRED_SPLITS}
    for sample_id, split in assignment_by_id.items():
        source_id = record_by_id[sample_id]["source_id"]
        source_splits[source_id].add(split)
        split_counts[split] += 1

    leaked = {source: sorted(splits) for source, splits in source_splits.items() if len(splits) > 1}
    if leaked:
        raise DatasetSplitError(f"Source leakage across splits detected: {dict(list(leaked.items())[:5])}.")
    empty = sorted(split for split, count in split_counts.items() if count == 0)
    if empty:
        raise DatasetSplitError(f"All three dataset splits must be non-empty; empty={empty}.")

    return {
        "schema_version": 1,
        "validator": "AURORA_SOURCE_ISOLATED_SPLITS_V1",
        "sample_count": len(approved_ids),
        "split_counts": split_counts,
        "source_count": len(source_splits),
        "source_isolated": True,
        "all_approved_samples_assigned_once": True,
        "training_started": False,
        "note": "Split integrity is verified, but this report does not prove source rights or model quality.",
    }
