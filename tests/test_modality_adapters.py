import hashlib
import io
import wave

import torch

import pytest

from aurora.modality_adapters import (
    ModalityAdapterError,
    default_decoder_registry,
)
from aurora.multimodal_dataset import VerifiedSample


def sample(modality, media_type, raw, metadata=None):
    return VerifiedSample(
        sample_id="sample-1", source_id="source-1", modality=modality,
        split="train", content_sha256=hashlib.sha256(raw).hexdigest(), media_type=media_type,
        metadata=metadata or {}, artifact_path=__import__("pathlib").Path("sample"),
        raw_bytes=raw,
    )


def test_symbolic_and_numeric_decoders():
    registry = default_decoder_registry()
    text = registry.decode(sample("text", "text/plain", "hello".encode()))
    assert text["token_ids"].shape == (1, 5)
    table = registry.decode(sample("tables", "text/csv", b"x,y\n1,2\n3,4\n"))
    assert table["values"].shape == (1, 2, 2)
    structured = registry.decode(sample(
        "scientific_data", "application/json", b'{"values":[[1,2],[3,4]]}'
    ))
    assert structured["values"].shape == (1, 2, 2)


def test_spatial_and_graph_decoders():
    registry = default_decoder_registry()
    spatial = registry.decode(sample(
        "spatial_motion", "application/json",
        b'{"coordinates":[[1,2],[3,4]],"kind_ids":[0,1]}'
    ))
    graph = registry.decode(sample(
        "graphs_knowledge", "application/json",
        b'{"node_features":[[1,2],[3,4]],"edges":[[0,1]]}'
    ))
    assert spatial["coordinates"].shape == (1, 2, 2)
    assert graph["edge_index"].shape == (1, 1, 2)


def test_pcm_wav_decoder_and_unsupported_video():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00\xff\x7f")
    registry = default_decoder_registry()
    audio = registry.decode(sample("audio", "audio/wav", buffer.getvalue(), {"sample_rate_hz": 16000}))
    assert audio["waveform"].shape == (1, 1, 2)
    with pytest.raises(ModalityAdapterError, match="video extra|No approved decoder"):
        registry.decode(sample("video", "video/mp4", b"binary"))


def test_geojson_and_obj_mesh_decoders():
    registry = default_decoder_registry()
    geo = registry.decode(sample(
        "geospatial", "application/geo+json",
        b'{"type":"LineString","coordinates":[[2.1,6.5],[2.2,6.6]]}'
    ))
    mesh = registry.decode(sample(
        "3d_geometry", "model/obj",
        b"o triangle\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
    ))
    assert geo["values"].shape == (1, 2, 2)
    assert mesh["coordinates"].shape == (1, 3, 3)
    assert mesh["kind_ids"].shape == (1, 3)


def test_embedded_gltf_position_accessor_decoder():
    import base64
    import json
    import struct

    raw = struct.pack("<6f", 0.0, 0.0, 0.0, 1.0, 2.0, 3.0)
    payload = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(raw), "uri": "data:application/octet-stream;base64," + base64.b64encode(raw).decode()}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(raw)}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    }
    decoded = default_decoder_registry().decode(sample(
        "3d_geometry", "model/gltf+json", json.dumps(payload).encode()
    ))
    assert decoded["coordinates"].shape == (1, 2, 3)
    assert torch.allclose(decoded["coordinates"][0, 1], torch.tensor([1.0, 2.0, 3.0]))


def test_midi_decoder_is_available_when_music_extra_is_installed():
    mido = pytest.importorskip("mido")
    buffer = io.BytesIO()
    midi = mido.MidiFile()
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.Message("note_on", note=60, velocity=90, time=0))
    track.append(mido.Message("note_off", note=60, velocity=0, time=480))
    midi.save(file=buffer)
    decoded = default_decoder_registry().decode(sample(
        "music", "application/x-midi", buffer.getvalue()
    ))
    assert decoded["token_ids"].ndim == 2
    assert decoded["token_ids"].size(1) > 2


def test_stereo_wav_is_safely_downmixed_to_mono_training_tensor():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\\x00\\x00\\x00\\x40\\x00\\x20\\x00\\x20")
    decoded = default_decoder_registry().decode(sample(
        "audio", "audio/wav", buffer.getvalue(), {"sample_rate_hz": 16000}
    ))
    assert decoded["waveform"].shape == (1, 1, 2)
