import hashlib
import io
import wave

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
