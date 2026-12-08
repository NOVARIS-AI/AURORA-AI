from __future__ import annotations

import pytest

from aurora.s1_lane_adapters import EXTENDED_LANE_CATALOGUE, normalize_extended_record


@pytest.mark.parametrize("lane,row", [
    ("audio_speech", {"transcription":"spoken words", "audio":{"path":"https://example.org/a.wav"}}),
    ("music", {"caption":"soft instrumental music", "audio":{"path":"https://example.org/m.wav"}}),
    ("video_motion", {"caption":"a person walks", "video":{"path":"https://example.org/v.mp4"}}),
    ("science_physics", {"question":"Why?", "answer":"Because."}),
    ("biology_microscopy", {"observation":"cells under microscope", "image":{"path":"https://example.org/c.png"}}),
    ("chemistry_molecules", {"smiles":"CCO", "formula":"C2H6O"}),
    ("geospatial", {"location":"Lagos", "caption":"urban satellite tile", "image":{"path":"https://example.org/t.png"}}),
    ("sensors_timeseries", {"sensor":"temperature", "series":[21,22,23]}),
    ("robotics_actions", {"instruction":"move the arm to the marked location", "video":{"path":"https://example.org/r.mp4"}}),
    ("three_d_spatial", {"object_name":"cube", "geometry":{"vertices":8}}),
    ("graphs_networks", {"node":"A", "edge":"A->B", "relation":"connected"}),
    ("documents", {"ocr":"invoice total 42", "image":{"path":"https://example.org/d.png"}}),
    ("haptics", {"tactile_description":"surface pressure sequence", "force":[1,2,3]}),
    ("real_time_streams", {"event":"door opened", "timestamp":"2026-12-08T00:00:00Z"}),
    ("long_context_memory", {"long_text":"A long-form document for context learning."}),
])
def test_extended_lane_normalizers_emit_safe_six_field_records(lane, row):
    record = normalize_extended_record(lane, row, 4, {"source_repo":"example/source"})
    assert set(record) == {"id","lane","modality","text","media_paths","metadata"}
    assert record["lane"] == lane
    assert record["text"]
    assert record["metadata"]["training_candidate"] is False
    assert record["metadata"]["training_status"] == "not_approved"
    assert all(not (item.get("reference") or "").startswith("/private") for item in record["media_paths"])


def test_catalogue_covers_exactly_the_fifteen_remaining_lanes():
    expected = {
        "audio_speech","music","video_motion","science_physics","biology_microscopy",
        "chemistry_molecules","geospatial","sensors_timeseries","robotics_actions",
        "three_d_spatial","graphs_networks","documents","haptics","real_time_streams",
        "long_context_memory",
    }
    assert {item["lane"] for item in EXTENDED_LANE_CATALOGUE} == expected
    assert all(item["enabled"] is False and item["training_candidate"] is False for item in EXTENDED_LANE_CATALOGUE)


def test_unknown_lane_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_extended_record("unknown_lane", {"text":"x"}, 0)
