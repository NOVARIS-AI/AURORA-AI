from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from aurora.hf_payload_ingest import _audio_payload, _disable_media_decoding, _materialize_row, _video_payload, ingest_hf_payload_candidates


REVISION = "a" * 40


class FakeHub:
    def __init__(self, token=None):
        pass

    def dataset_info(self, repo_id):
        return SimpleNamespace(
            sha=REVISION,
            cardData={"license": "mit"},
            gated=False,
            private=False,
        )


def install_fakes(monkeypatch, tmp_path, rows):
    readme = tmp_path / "README.md"
    readme.write_text("Dataset documentation. Original dataset contents and terms described here.", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=FakeHub,
        hf_hub_download=lambda **kwargs: str(readme),
    ))
    calls = []
    def load_dataset(repo_id, *, split, streaming, revision, token=None, name=None, trust_remote_code=False):
        calls.append((repo_id, split, streaming, revision))
        return iter(rows)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=load_dataset,
        get_dataset_config_names=lambda *args, **kwargs: ["default"],
        get_dataset_split_names=lambda *args, **kwargs: ["train", "validation"],
    ))
    return calls


def test_payload_ingest_stages_pinned_text_but_never_approves_training(tmp_path, monkeypatch):
    calls = install_fakes(monkeypatch, tmp_path, [
        {"text": "AURORA learns from a bounded public text sample."},
        {"text": "Second independent sample."},
    ])
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [{
        "lane": "text_language",
        "candidates": [{
            "repo_id": "org/public-text",
            "revision": REVISION,
            "training_candidate": True,
            "license_claim": "MIT",
        }],
    }]}), encoding="utf-8")
    output = tmp_path / "out"
    report = ingest_hf_payload_candidates(discovery, output_dir=output, max_datasets=2, rows_per_dataset=2)
    assert calls == [("org/public-text", "train", True, REVISION)]
    assert report["samples_staged"] == 2
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["training_approved"] is False
    assert manifest["training_started"] is False
    assert all(row["metadata"]["training_status"] == "not_approved" for row in manifest["records"])
    assert all((output / "staging" / row["artifact_ref"]).is_file() for row in manifest["records"])


def test_payload_ingest_skips_non_allowlisted_sources(tmp_path, monkeypatch):
    class RestrictedHub(FakeHub):
        def dataset_info(self, repo_id):
            return SimpleNamespace(
                sha=REVISION,
                cardData={"license": "cc-by-nc-4.0"},
                gated=False,
                private=False,
            )
    readme = tmp_path / "README.md"
    readme.write_text("Non-commercial research only.", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=RestrictedHub,
        hf_hub_download=lambda **kwargs: str(readme),
    ))
    calls = []
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=lambda *args, **kwargs: calls.append((args, kwargs)) or iter([{"text": "not ingested"}])
    ))
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [{
        "lane": "text_language",
        "candidates": [{"repo_id": "org/restricted", "revision": REVISION, "training_candidate": True}],
    }]}), encoding="utf-8")
    report = ingest_hf_payload_candidates(discovery, output_dir=tmp_path / "out")
    assert report["samples_staged"] == 0
    assert calls == []
    assert report["outcomes"][0]["status"] == "skipped_license_or_access_policy"


def test_payload_ingest_skips_repo_when_revision_changes(tmp_path, monkeypatch):
    calls = install_fakes(monkeypatch, tmp_path, [{"text": "must not load"}])
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [{
        "lane": "text_language",
        "candidates": [{
            "repo_id": "org/changed",
            "revision": "b" * 40,
            "training_candidate": True,
        }],
    }]}), encoding="utf-8")
    report = ingest_hf_payload_candidates(discovery, output_dir=tmp_path / "out")
    assert report["samples_staged"] == 0
    assert calls == []
    assert report["outcomes"][0]["status"] == "skipped_revision_changed_since_discovery"



def test_materializer_preserves_numeric_and_graph_native_structures():
    from aurora.hf_payload_ingest import _materialize_row
    import json
    modality, raw, media_type, metadata = _materialize_row(
        {"values": [[1, 2], [3, 4]], "question": "forecast"},
        "sensors_timeseries",
    )
    assert modality == "sensor_timeseries"
    assert media_type == "application/json"
    assert json.loads(raw)["values"] == [[1, 2], [3, 4]]
    assert metadata["feature_width"] == 2

    modality, raw, media_type, metadata = _materialize_row(
        {"nodes": [[1.0, 0.0], [0.0, 1.0]], "edges": [[0, 1]]},
        "graphs_networks",
    )
    assert modality == "graphs_knowledge"
    assert media_type == "application/json"
    assert len(json.loads(raw)["edges"]) == 1


def test_materializer_extracts_long_context_and_code_as_symbolic_payloads():
    from aurora.hf_payload_ingest import _materialize_row
    modality, raw, media_type, _ = _materialize_row(
        {"content": "A longer document body."}, "long_context_memory"
    )
    assert modality == "documents"
    assert media_type == "text/plain"
    assert b"A longer document body." in raw

    modality, raw, media_type, _ = _materialize_row(
        {"code": "print('hello')"}, "code_software"
    )
    assert modality == "code"
    assert media_type == "text/x-source-code"
    assert b"print('hello')" in raw



def test_payload_ingest_resolves_nondefault_config_and_full_split_without_remote_code(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text("Dataset documentation.", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=FakeHub,
        hf_hub_download=lambda **kwargs: str(readme),
    ))
    calls = []
    def load_dataset(repo_id, *, name, split, streaming, revision, token=None, trust_remote_code=False):
        calls.append((repo_id, name, split, streaming, revision, trust_remote_code))
        return iter([{"text": "A sample from the full source split."}])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=load_dataset,
        get_dataset_config_names=lambda *args, **kwargs: ["paper", "textbook"],
        get_dataset_split_names=lambda *args, **kwargs: ["full"],
    ))
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [{
        "lane": "science_physics",
        "candidates": [{
            "repo_id": "org/science",
            "revision": REVISION,
            "training_candidate": True,
        }],
    }]}), encoding="utf-8")
    report = ingest_hf_payload_candidates(discovery, output_dir=tmp_path / "out")
    assert calls == [("org/science", "paper", "full", True, REVISION, False)]
    assert report["outcomes"][0]["config_name"] == "paper"
    assert report["outcomes"][0]["source_split"] == "full"
    assert report["samples_staged"] == 1


def test_payload_ingest_never_falls_back_to_validation_or_test(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text("Dataset documentation.", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=FakeHub,
        hf_hub_download=lambda **kwargs: str(readme),
    ))
    calls = []
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=lambda *args, **kwargs: calls.append((args, kwargs)),
        get_dataset_config_names=lambda *args, **kwargs: ["default"],
        get_dataset_split_names=lambda *args, **kwargs: ["validation", "test"],
    ))
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [{
        "lane": "text_language",
        "candidates": [{"repo_id": "org/eval-only", "revision": REVISION, "training_candidate": True}],
    }]}), encoding="utf-8")
    report = ingest_hf_payload_candidates(discovery, output_dir=tmp_path / "out")
    assert calls == []
    assert report["outcomes"][0]["status"] == "skipped_no_safe_source_split"


def test_payload_ingest_selects_sources_round_robin_across_lanes(tmp_path, monkeypatch):
    calls = install_fakes(monkeypatch, tmp_path, [{"text": "balanced sample"}])
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [
        {"lane": "text_language", "candidates": [
            {"repo_id": "org/text-a", "revision": REVISION, "training_candidate": True, "downloads": 100},
            {"repo_id": "org/text-b", "revision": REVISION, "training_candidate": True, "downloads": 90},
        ]},
        {"lane": "audio_speech", "candidates": [
            {"repo_id": "org/audio-a", "revision": REVISION, "training_candidate": True, "downloads": 50},
        ]},
        {"lane": "video_motion", "candidates": [
            {"repo_id": "org/video-a", "revision": REVISION, "training_candidate": True, "downloads": 25},
        ]},
    ]}), encoding="utf-8")
    report = ingest_hf_payload_candidates(
        discovery, output_dir=tmp_path / "out", max_datasets=3, rows_per_dataset=1
    )
    assert [call[0] for call in calls] == ["org/audio-a", "org/text-a", "org/video-a"]
    assert report["datasets_attempted"] == 3


def test_payload_ingest_times_out_a_slow_dataset_and_continues(tmp_path, monkeypatch):
    import time
    readme = tmp_path / "README.md"
    readme.write_text("Dataset documentation.", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=FakeHub,
        hf_hub_download=lambda **kwargs: str(readme),
    ))
    def load_dataset(repo_id, **kwargs):
        if repo_id == "org/slow":
            def slow_rows():
                time.sleep(5.5)
                yield {"text": "too late"}
            return slow_rows()
        return iter([{"text": "fast source sample"}])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=load_dataset,
        get_dataset_config_names=lambda *args, **kwargs: ["default"],
        get_dataset_split_names=lambda *args, **kwargs: ["train"],
    ))
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [{
        "lane": "text_language",
        "candidates": [
            {"repo_id": "org/slow", "revision": REVISION, "training_candidate": True, "downloads": 100},
            {"repo_id": "org/fast", "revision": REVISION, "training_candidate": True, "downloads": 50},
        ],
    }]}), encoding="utf-8")
    report = ingest_hf_payload_candidates(
        discovery, output_dir=tmp_path / "out", max_datasets=2,
        rows_per_dataset=1, source_timeout_seconds=5,
    )
    assert report["outcomes"][0]["status"] == "source_timeout"
    assert report["outcomes"][1]["rows_staged"] == 1
    assert report["samples_staged"] == 1


def test_structured_lanes_keep_typed_json_payloads():
    chemistry = _materialize_row(
        {"smiles": "CCO", "molecular_formula": "C2H6O", "target": 1.2},
        "chemistry_molecules",
    )
    assert chemistry is not None
    assert chemistry[0] == "scientific_data"
    assert chemistry[2] == "application/json"
    assert json.loads(chemistry[1])["smiles"] == "CCO"

    geo = _materialize_row(
        {"geometry": {"type": "Point", "coordinates": [7.5, 9.0]}, "properties": {"class": "land"}},
        "geospatial",
    )
    assert geo is not None
    assert geo[0] == "geospatial"
    assert geo[2] == "application/geo+json"
    assert json.loads(geo[1])["geometry"]["coordinates"] == [7.5, 9.0]

    table = _materialize_row(
        {"question": "Which row?", "table": [["name", "value"], ["A", 3]]},
        "structured_data",
    )
    assert table is not None
    assert table[0] == "tables"
    assert table[2] == "application/json"
    assert json.loads(table[1])["table"][1][1] == 3

    sensor = _materialize_row(
        {"timestamp": [1, 2], "acceleration": [[0.1, 0.2], [0.3, 0.4]]},
        "sensors_timeseries",
    )
    assert sensor is not None
    assert sensor[0] == "sensor_timeseries"
    assert sensor[2] == "application/json"
    assert "acceleration" in json.loads(sensor[1])


def test_audio_payload_preserves_encoded_wav_and_bounds_file_size(tmp_path):
    import io
    import wave
    out = io.BytesIO()
    with wave.open(out, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(8000)
        handle.writeframes(b"\x00\x00" * 16)
    raw = out.getvalue()
    result = _audio_payload({"bytes": raw})
    assert result is not None
    assert result[0] == raw
    assert result[1] == "audio/wav"
    assert result[2]["encoding"] == "audio/wav"
    assert _audio_payload({"bytes": raw}, max_bytes=8) is None


def test_video_payload_detects_mp4_and_webm_signatures():
    mp4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 12
    webm = b"\x1aE\xdf\xa3" + b"\x00" * 12
    assert _video_payload({"bytes": mp4}) == (mp4, "video/mp4")
    assert _video_payload({"bytes": webm}) == (webm, "video/webm")
    assert _video_payload({"bytes": b"not video"}) is None


def test_audio_and_video_rows_stage_as_real_media():
    audio = _materialize_row(
        {"audio": {"bytes": b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 16}},
        "audio_speech",
    )
    assert audio is not None
    assert audio[0] == "audio"
    assert audio[2] == "audio/wav"

    video = _materialize_row(
        {"video": {"bytes": b"\x00\x00\x00\x18ftypisom" + b"\x00" * 12}},
        "video_motion",
    )
    assert video is not None
    assert video[0] == "video"
    assert video[2] == "video/mp4"


def test_image_materializer_handles_lists_of_encoded_image_features():
    from aurora.hf_payload_ingest import _materialize_row
    import io
    from PIL import Image
    output = io.BytesIO()
    Image.new("RGB", (3, 2), (10, 20, 30)).save(output, format="PNG")
    result = _materialize_row(
        {"images": [{"bytes": None, "path": None}, {"bytes": output.getvalue(), "path": None}],
         "texts": [{"user": "Describe this page."}]},
        "images_diagrams",
    )
    assert result is not None
    assert result[0] == "images"
    assert result[2] == "image/png"
    assert result[3] == {"width": 3, "height": 2}
    assert result[1].startswith(b"\x89PNG\r\n\x1a\n")


def test_text_metadata_is_not_mislabeled_as_geospatial_payload():
    result = _materialize_row(
        {"description": "A satellite observation with a textual caption."},
        "geospatial",
    )
    assert result is not None
    assert result[0] == "text"
    assert result[2] == "text/plain"
    assert result[3]["representation"] == "text_metadata_or_caption"



def test_streaming_media_decode_is_disabled_before_feature_casts():
    class Dataset:
        def __init__(self):
            self.decode_value = None

        def decode(self, value):
            self.decode_value = value
            return self

    dataset = Dataset()
    result = _disable_media_decoding(dataset, SimpleNamespace())
    assert result is dataset
    assert dataset.decode_value is False


def test_media_columns_are_cast_to_encoded_audio_and_video_features():
    class Audio:
        def __init__(self, decode=True):
            self.decode = decode

    class Video:
        def __init__(self, decode=True):
            self.decode = decode

    class Dataset:
        features = {"speech": Audio(), "clip": Video(), "caption": str()}

        def __init__(self):
            self.casts = []

        def cast_column(self, name, feature):
            self.casts.append((name, type(feature).__name__, feature.decode))
            return self

    dataset = Dataset()
    result = _disable_media_decoding(dataset, SimpleNamespace(Audio=Audio, Video=Video))
    assert result is dataset
    assert dataset.casts == [("speech", "Audio", False), ("clip", "Video", False)]


def test_payload_ingest_selects_first_available_preferred_config(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text("Dataset documentation.", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=FakeHub, hf_hub_download=lambda **kwargs: str(readme),
    ))
    calls = []
    def load_dataset(repo_id, *, name, split, streaming, revision, token=None, trust_remote_code=False):
        calls.append(name)
        return iter([{"text": "Yoruba speech transcript metadata"}])
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=load_dataset,
        get_dataset_config_names=lambda *args, **kwargs: ["af_za", "yo_ng", "ig_ng"],
        get_dataset_split_names=lambda *args, **kwargs: ["train"],
    ))
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [{
        "lane": "audio_speech", "candidates": [{
            "repo_id": "google/fleurs", "revision": REVISION, "training_candidate": True,
            "config_names": ["yo_ng", "ig_ng", "ha_ng"],
        }],
    }]}), encoding="utf-8")
    report = ingest_hf_payload_candidates(discovery, output_dir=tmp_path / "out")
    assert calls == ["yo_ng"]
    assert report["outcomes"][0]["config_name"] == "yo_ng"



def test_document_materializer_stages_native_pdf_and_docx_features():
    import io
    import zipfile
    from aurora.hf_payload_ingest import _materialize_row
    pdf = b"%PDF-1.7\\n1 0 obj<</Type/Catalog>>endobj\\n%%EOF"
    result = _materialize_row({"pdf": {"bytes": pdf, "path": None}, "text": "A document"}, "documents")
    assert result is not None
    assert result[0] == "documents"
    assert result[2] == "application/pdf"
    assert result[1] == pdf
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", "<document/>")
    docx = _materialize_row({"document": {"bytes": output.getvalue(), "path": None}}, "documents")
    assert docx is not None
    assert docx[2] == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def test_document_hf_uri_resolves_only_pinned_repo_paths():
    from aurora.hf_payload_ingest import _document_file_name
    assert _document_file_name(
        {"pdf": {"path": f"hf://datasets/org/docs@{REVISION}/papers/sample.pdf"}},
        "org/docs", REVISION,
    ) == "papers/sample.pdf"
    assert _document_file_name(
        {"pdf": {"path": f"hf://datasets/other/docs@{REVISION}/papers/sample.pdf"}},
        "org/docs", REVISION,
    ) is None
    assert _document_file_name(
        {"pdf": {"path": f"hf://datasets/org/docs@{REVISION}/../private.pdf"}},
        "org/docs", REVISION,
    ) is None

def test_video_file_name_download_stages_actual_mp4_not_caption(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text("Dataset documentation.", encoding="utf-8")
    video = tmp_path / "clip_00000.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 24)
    def download(*, repo_id, filename, repo_type, revision, token=None):
        if filename == "README.md":
            return str(readme)
        assert filename == "videos/000/clip_00000.mp4"
        return str(video)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=FakeHub, hf_hub_download=download))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=lambda *args, **kwargs: iter([{
            "file_name": "videos/000/clip_00000.mp4", "caption": "A character speaking"
        }]),
        get_dataset_config_names=lambda *args, **kwargs: ["default"],
        get_dataset_split_names=lambda *args, **kwargs: ["train"],
    ))
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [{
        "lane": "video_motion", "candidates": [{
            "repo_id": "org/video", "revision": REVISION, "training_candidate": True,
        }],
    }]}), encoding="utf-8")
    out = tmp_path / "out"
    report = ingest_hf_payload_candidates(discovery, output_dir=out)
    assert report["samples_staged"] == 1
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["records"][0]["modality"] == "video"
    assert manifest["records"][0]["media_type"] == "video/mp4"
    assert (out / "staging" / manifest["records"][0]["artifact_ref"]).read_bytes() == video.read_bytes()


def test_video_hf_uri_in_video_feature_downloads_native_clip(tmp_path, monkeypatch):
    from aurora.hf_payload_ingest import _video_file_name
    assert _video_file_name(
        {"video": {"bytes": None, "path": f"hf://datasets/org/video@{REVISION}/videos/000/clip_00000.mp4"}},
        "org/video", REVISION,
    ) == "videos/000/clip_00000.mp4"
    assert _video_file_name(
        {"video": {"path": f"hf://datasets/other/repo@{REVISION}/videos/clip.mp4"}},
        "org/video", REVISION,
    ) is None

    readme = tmp_path / "README.md"
    readme.write_text("Dataset documentation.", encoding="utf-8")
    video = tmp_path / "clip_00000.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 24)
    downloads = []
    def download(*, repo_id, filename, repo_type, revision, token=None):
        downloads.append(filename)
        return str(readme if filename == "README.md" else video)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=FakeHub, hf_hub_download=download,
    ))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=lambda *args, **kwargs: iter([{
            "video": {"bytes": None, "path": f"hf://datasets/org/video@{REVISION}/videos/000/clip_00000.mp4"},
            "clip_id": "clip_00000",
        }]),
        get_dataset_config_names=lambda *args, **kwargs: ["default"],
        get_dataset_split_names=lambda *args, **kwargs: ["train"],
    ))
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [{
        "lane": "video_motion", "candidates": [{
            "repo_id": "org/video", "revision": REVISION, "training_candidate": True,
        }],
    }]}), encoding="utf-8")
    out = tmp_path / "out"
    report = ingest_hf_payload_candidates(discovery, output_dir=out)
    assert report["samples_staged"] == 1
    assert "videos/000/clip_00000.mp4" in downloads
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["records"][0]["modality"] == "video"
    assert manifest["records"][0]["media_type"] == "video/mp4"


def test_media_extensions_cannot_fake_audio_or_video_signatures(tmp_path):
    fake_mp4 = tmp_path / "fake.mp4"
    fake_mp4.write_bytes(b"this is not an MP4 container")
    fake_wav = tmp_path / "fake.wav"
    fake_wav.write_bytes(b"not a RIFF/WAVE payload")
    assert _video_payload({"path": str(fake_mp4)}) is None
    assert _audio_payload({"path": str(fake_wav)}) is None


def test_video_file_name_rejects_windows_style_traversal(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text("Dataset documentation.", encoding="utf-8")
    downloads = []
    def download(*, repo_id, filename, repo_type, revision, token=None):
        downloads.append(filename)
        return str(readme)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        HfApi=FakeHub, hf_hub_download=download,
    ))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=lambda *args, **kwargs: iter([{
            "file_name": r"..\\private\\clip.mp4", "caption": "caption only"
        }]),
        get_dataset_config_names=lambda *args, **kwargs: ["default"],
        get_dataset_split_names=lambda *args, **kwargs: ["train"],
    ))
    discovery = tmp_path / "discovery.json"
    discovery.write_text(json.dumps({"lanes": [{
        "lane": "video_motion", "candidates": [{
            "repo_id": "org/video", "revision": REVISION, "training_candidate": True,
        }],
    }]}), encoding="utf-8")
    report = ingest_hf_payload_candidates(discovery, output_dir=tmp_path / "out")
    assert downloads == ["README.md"]
    assert report["samples_staged"] == 1
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["records"][0]["modality"] == "text"
