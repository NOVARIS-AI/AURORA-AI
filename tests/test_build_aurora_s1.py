from __future__ import annotations

from scripts.build_aurora_s1 import LANE_REGISTRY, normalize_record


def test_user_starter_lanes_are_preserved():
    assert [x["lane"] for x in LANE_REGISTRY] == [
        "text_language", "code_software", "mathematics",
        "images_diagrams", "structured_data",
    ]


def test_math_normalizer_uses_solution_not_hidden_think_protocol():
    entry = next(x for x in LANE_REGISTRY if x["lane"] == "mathematics")
    record = normalize_record(entry, {"problem": "2+2?", "solution": "4"}, 0, {})
    assert record is not None
    assert record["text"] == "Problem:\\n2+2?\\n\\nSolution:\\n4"
    assert "<think>" not in record["text"]


def test_all_records_share_the_six_field_envelope_and_pending_approvals():
    entry = next(x for x in LANE_REGISTRY if x["lane"] == "text_language")
    record = normalize_record(entry, {"text": "A short educational sample"}, 3, {"source_revision": "a" * 40})
    assert record is not None
    assert set(record) == {"id", "lane", "modality", "text", "media_paths", "metadata"}
    assert record["metadata"]["rights_status"] == "pending"
    assert record["metadata"]["training_status"] == "not_approved"


def test_image_normalizer_does_not_materialize_binary_media():
    entry = next(x for x in LANE_REGISTRY if x["lane"] == "images_diagrams")
    record = normalize_record(entry, {"texts": [{"user": "What is shown?", "assistant": "A diagram"}],
                                      "images": [{"path": "/private/local/file.png", "bytes": b"abc"}]}, 1, {})
    assert record is not None
    assert record["media_paths"]
    assert record["metadata"]["media_payload_policy"] == "reference_only_no_binary_write"
