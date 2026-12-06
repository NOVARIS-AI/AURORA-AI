import json

from aurora import modality_discovery as discovery


def test_infers_modalities_from_hub_tags_and_features():
    assert discovery._infer_modalities(
        ["automatic-speech-recognition", "audio"],
        ["audio", "sentence"],
        ["automatic-speech-recognition"],
    ) == ["audio", "speech"]


def test_discovery_balances_queries_and_records_rights_as_pending(tmp_path, monkeypatch):
    calls = []

    def fake_request(url, **kwargs):
        calls.append(url)
        if "/api/datasets?" in url:
            if "search=video" in url:
                return [{"id": "org/video-set"}]
            if "search=audio" in url:
                return [{"id": "org/audio-set"}]
            return []
        if url.endswith("/api/datasets/org/video-set"):
            return {
                "id": "org/video-set", "sha": "rev-video",
                "tags": ["video"], "cardData": {"license": "cc-by-4.0"},
            }
        if url.endswith("/api/datasets/org/audio-set"):
            return {
                "id": "org/audio-set", "sha": "rev-audio",
                "tags": ["audio"], "cardData": {"license": "cc-by-4.0"},
            }
        if "/info?" in url and "video-set" in url:
            return {"dataset_info": {"default": {"features": {"video": {"_type": "Video"}, "text": {"_type": "Value"}}}}}
        if "/info?" in url and "audio-set" in url:
            return {"dataset_info": {"default": {"features": {"audio": {"_type": "Audio"}, "sentence": {"_type": "Value"}}}}}
        raise AssertionError(url)

    monkeypatch.setattr(discovery, "_request_json", fake_request)
    monkeypatch.setattr(discovery.time, "sleep", lambda _: None)
    report = discovery.discover_modality_candidates(
        tmp_path / "report.json",
        searches={"video": ["video"], "audio": ["audio"]},
        max_datasets=10,
        per_search=2,
        pause_seconds=0,
    )
    assert report["candidate_count"] == 2
    assert report["modality_candidate_counts"]["video"] == 1
    assert "audio" in report["modality_candidate_counts"]
    assert report["policy"]["training_approved"] is False
    assert all(x["rights_status"] == "pending" for x in report["candidates"])
    assert (tmp_path / "report.json").is_file()
