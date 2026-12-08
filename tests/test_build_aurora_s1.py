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
    assert record["text"] == "Problem:\n2+2?\n\nSolution:\n4"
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

def test_ai2d_qa_normalizer_keeps_question_answer_and_image_reference():
    entry = next(x for x in LANE_REGISTRY if x["lane"] == "images_diagrams")
    row = {"images": [{"path": "https://example.org/diagram.png"}],
           "qa": [{"inputs": "What does the diagram show?",
                   "choices_list": ["A", "B", "C", "D"], "labels": 2}]}
    record = normalize_record(entry, row, 7, {"training_candidate": False})
    assert record is not None
    assert "What does the diagram show?" in record["text"]
    assert "Answer: C" in record["text"]
    assert record["media_paths"][0]["modality"] == "image"

def test_wikitablequestions_normalizer_renders_table_and_answer():
    entry = next(x for x in LANE_REGISTRY if x["lane"] == "structured_data")
    row = {"question": "Which team won?", "answers": ["Falcons"],
           "table": {"header": ["Team", "Wins"],
                     "rows": [["Falcons", "8"], ["Bears", "5"]],
                     "name": "tables/example.csv"}}
    record = normalize_record(entry, row, 8, {})
    assert record is not None
    assert "| Team | Wins |" in record["text"]
    assert "| Falcons | 8 |" in record["text"]
    assert "Question: Which team won?" in record["text"]
    assert "Answer: Falcons" in record["text"]
    assert record["metadata"]["table_source_name"] == "tables/example.csv"

def test_vision_and_structured_sources_are_enabled_but_metadata_gated():
    lanes = {item["lane"]: item for item in LANE_REGISTRY}
    for lane in ("images_diagrams", "structured_data"):
        assert lanes[lane]["enabled"] is True
        assert lanes[lane]["automatic_license_check"] is True
        assert lanes[lane]["upstream_license_claim"].startswith("CC BY-SA 4.0")


def test_manifest_builder_catalogues_all_twenty_lanes():
    from aurora.s1_lane_adapters import EXTENDED_LANE_CATALOGUE
    assert len(LANE_REGISTRY) + len(EXTENDED_LANE_CATALOGUE) == 20


def test_extended_lane_normalizer_is_connected_to_s1_builder():
    from scripts.build_aurora_s1 import normalize_record
    entry = {"lane":"audio_speech","modality":"audio_text"}
    record = normalize_record(entry, {"transcription":"hello world"}, 9, {"source_repo":"example/audio"})
    assert record["lane"] == "audio_speech"
    assert "hello world" in record["text"]
    assert record["metadata"]["training_candidate"] is False
