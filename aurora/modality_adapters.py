"""Explicit, non-executable adapters from verified sample bytes to tensors.

Only documented formats are enabled by default. No pickle, shell, notebook, or
user-supplied Python code is executed during dataset decoding.
"""
from __future__ import annotations

import array
import csv
import io
import json
import math
import wave
from collections.abc import Callable
from typing import Any

import torch
from torch.nn import functional as F

from aurora.multimodal_dataset import VerifiedSample


class ModalityAdapterError(ValueError):
    """Raised when a verified artifact has no safe decoder or invalid content."""


Decoder = Callable[[VerifiedSample], dict[str, torch.Tensor]]


def _json_object(sample: VerifiedSample) -> dict[str, Any]:
    try:
        value = json.loads(sample.read_bytes().decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModalityAdapterError(f"Invalid UTF-8 JSON sample {sample.sample_id}: {exc}") from exc
    if not isinstance(value, dict):
        raise ModalityAdapterError("Structured JSON samples must be an object.")
    return value


def _finite_matrix(value: Any, label: str) -> torch.Tensor:
    if not isinstance(value, list) or not value or not all(isinstance(row, list) and row for row in value):
        raise ModalityAdapterError(f"{label} must be a non-empty list of numeric rows.")
    width = len(value[0])
    if any(len(row) != width for row in value):
        raise ModalityAdapterError(f"{label} rows must have a consistent feature width.")
    try:
        flat = [float(item) for row in value for item in row]
    except (TypeError, ValueError) as exc:
        raise ModalityAdapterError(f"{label} must contain only numeric values.") from exc
    if not all(math.isfinite(item) for item in flat):
        raise ModalityAdapterError(f"{label} must contain only finite numeric values.")
    return torch.tensor(value, dtype=torch.float32).unsqueeze(0)


def decode_symbolic(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    if sample.media_type not in {
        "text/plain", "text/markdown", "text/x-source-code", "application/x-latex",
        "text/turtle", "application/x-ndjson", "application/json",
    }:
        raise ModalityAdapterError(
            f"Symbolic decoder does not parse {sample.media_type}; PDF/DOCX need dedicated parsers."
        )
    try:
        text = sample.read_bytes().decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ModalityAdapterError(f"Sample {sample.sample_id} is not valid UTF-8.") from exc
    if not text.strip():
        raise ModalityAdapterError("Symbolic sample is empty.")
    return {"token_ids": torch.tensor(list(text.encode("utf-8")), dtype=torch.long).unsqueeze(0)}



def decode_document(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    """Extract readable text from PDF or DOCX using optional parsers."""
    if sample.media_type == "application/pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ModalityAdapterError("PDF decoding requires the documents extra: pip install -e '.[documents]'.") from exc
        try:
            reader = PdfReader(io.BytesIO(sample.read_bytes()))
            text = "\\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise ModalityAdapterError(f"PDF parser rejected sample: {exc}") from exc
    elif sample.media_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        try:
            from docx import Document
        except ImportError as exc:
            raise ModalityAdapterError("DOCX decoding requires the documents extra: pip install -e '.[documents]'.") from exc
        try:
            document = Document(io.BytesIO(sample.read_bytes()))
            parts = [paragraph.text for paragraph in document.paragraphs]
            for table in document.tables:
                parts.extend(" | ".join(cell.text for cell in row.cells) for row in table.rows)
            text = "\\n".join(parts)
        except Exception as exc:
            raise ModalityAdapterError(f"DOCX parser rejected sample: {exc}") from exc
    else:
        raise ModalityAdapterError(f"Unsupported document media type: {sample.media_type}.")
    if not text.strip():
        raise ModalityAdapterError("Document contains no extractable text.")
    return {"token_ids": torch.tensor(list(text.encode("utf-8")), dtype=torch.long).unsqueeze(0)}


def decode_numeric_json(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    payload = _json_object(sample)
    if "values" not in payload:
        raise ModalityAdapterError("Numeric JSON must contain a 'values' matrix.")
    return {"values": _finite_matrix(payload["values"], "values")}


def decode_numeric_csv(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    try:
        rows = list(csv.reader(io.StringIO(sample.read_bytes().decode("utf-8-sig", errors="strict"))))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ModalityAdapterError(f"Invalid numeric CSV: {exc}") from exc
    if len(rows) < 2 or not rows[0]:
        raise ModalityAdapterError("Numeric CSV needs a header and at least one data row.")
    if len(set(rows[0])) != len(rows[0]) or any(not item.strip() for item in rows[0]):
        raise ModalityAdapterError("CSV header names must be non-empty and unique.")
    try:
        values = [[float(cell) for cell in row] for row in rows[1:]]
    except ValueError as exc:
        raise ModalityAdapterError("CSV data rows must contain numeric values only.") from exc
    tensor = _finite_matrix(values, "CSV values")
    if tensor.size(-1) != len(rows[0]):
        raise ModalityAdapterError("CSV data column count does not match its header.")
    return {"values": tensor}


def decode_spatial_json(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    payload = _json_object(sample)
    coordinates = _finite_matrix(payload.get("coordinates"), "coordinates")
    kind_ids = payload.get("kind_ids")
    if not isinstance(kind_ids, list) or len(kind_ids) != coordinates.size(1):
        raise ModalityAdapterError("kind_ids must contain one integer type per coordinate row.")
    if any(not isinstance(item, int) or isinstance(item, bool) or not 0 <= item < 32 for item in kind_ids):
        raise ModalityAdapterError("kind_ids must be integers in [0,31].")
    return {
        "coordinates": coordinates,
        "kind_ids": torch.tensor(kind_ids, dtype=torch.long).unsqueeze(0),
    }


def _flatten_geojson_positions(value: Any, output: list[list[float]]) -> None:
    if not isinstance(value, list):
        return
    if value and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
        row = [float(item) for item in value]
        if len(row) not in (2, 3, 4) or not all(math.isfinite(item) for item in row):
            raise ModalityAdapterError("GeoJSON positions must contain 2-4 finite coordinates.")
        output.append(row)
        return
    for child in value:
        _flatten_geojson_positions(child, output)


def decode_geojson(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    """Extract coordinate sequences from GeoJSON without discarding source bytes."""
    try:
        payload = json.loads(sample.read_bytes().decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModalityAdapterError(f"Invalid GeoJSON: {exc}") from exc
    positions: list[list[float]] = []

    def visit(item: Any) -> None:
        if not isinstance(item, dict):
            raise ModalityAdapterError("GeoJSON objects must be JSON objects.")
        kind = item.get("type")
        if kind == "FeatureCollection":
            features = item.get("features")
            if not isinstance(features, list):
                raise ModalityAdapterError("FeatureCollection.features must be a list.")
            for feature in features:
                visit(feature)
        elif kind == "Feature":
            geometry = item.get("geometry")
            if geometry is not None:
                visit(geometry)
        elif kind in {"Point", "MultiPoint", "LineString", "MultiLineString",
                      "Polygon", "MultiPolygon", "GeometryCollection"}:
            if kind == "GeometryCollection":
                geometries = item.get("geometries")
                if not isinstance(geometries, list):
                    raise ModalityAdapterError("GeometryCollection.geometries must be a list.")
                for geometry in geometries:
                    visit(geometry)
            else:
                _flatten_geojson_positions(item.get("coordinates"), positions)
        else:
            raise ModalityAdapterError(f"Unsupported GeoJSON object type: {kind!r}.")

    visit(payload)
    if not positions:
        raise ModalityAdapterError("GeoJSON contains no coordinate positions.")
    widths = {len(row) for row in positions}
    if len(widths) != 1:
        raise ModalityAdapterError("GeoJSON coordinate dimensions must be consistent.")
    return {"values": _finite_matrix(positions, "GeoJSON coordinates")}


def decode_obj_mesh(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    """Read OBJ vertex records; face topology is retained only in source provenance."""
    try:
        text = sample.read_bytes().decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ModalityAdapterError("OBJ mesh must be UTF-8 text.") from exc
    vertices: list[list[float]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        fields = line.strip().split()
        if fields and fields[0] == "v":
            if len(fields) < 4:
                raise ModalityAdapterError(f"OBJ vertex on line {line_number} needs x, y and z.")
            try:
                vertex = [float(value) for value in fields[1:4]]
            except ValueError as exc:
                raise ModalityAdapterError(f"Invalid OBJ vertex on line {line_number}.") from exc
            if not all(math.isfinite(value) for value in vertex):
                raise ModalityAdapterError(f"Non-finite OBJ vertex on line {line_number}.")
            vertices.append(vertex)
    if not vertices:
        raise ModalityAdapterError("OBJ contains no vertex records.")
    coordinates = _finite_matrix(vertices, "OBJ vertices")
    return {
        "coordinates": coordinates,
        "kind_ids": torch.zeros(1, len(vertices), dtype=torch.long),
    }


def decode_gltf_embedded(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    """Read glTF JSON POSITION accessors only when every buffer is embedded as a data URI."""
    import base64
    import re
    import struct

    try:
        payload = _json_object(sample)
        buffers = payload.get("buffers")
        views = payload.get("bufferViews")
        accessors = payload.get("accessors")
        meshes = payload.get("meshes")
        if not all(isinstance(value, list) for value in (buffers, views, accessors, meshes)):
            raise ModalityAdapterError("glTF needs buffers, bufferViews, accessors and meshes arrays.")
        decoded_buffers: list[bytes] = []
        for buffer in buffers:
            uri = buffer.get("uri") if isinstance(buffer, dict) else None
            match = re.fullmatch(r"data:application/octet-stream;base64,([A-Za-z0-9+/=]+)", uri or "")
            if not match:
                raise ModalityAdapterError("Only embedded base64 application/octet-stream glTF buffers are accepted; external URIs are blocked.")
            raw = base64.b64decode(match.group(1), validate=True)
            if len(raw) != buffer.get("byteLength"):
                raise ModalityAdapterError("glTF embedded buffer byteLength mismatch.")
            decoded_buffers.append(raw)
        vertices: list[list[float]] = []
        for mesh in meshes:
            primitives = mesh.get("primitives", []) if isinstance(mesh, dict) else []
            for primitive in primitives:
                accessor_index = primitive.get("attributes", {}).get("POSITION")
                if not isinstance(accessor_index, int) or not 0 <= accessor_index < len(accessors):
                    continue
                accessor = accessors[accessor_index]
                if accessor.get("componentType") != 5126 or accessor.get("type") != "VEC3":
                    raise ModalityAdapterError("glTF POSITION must use float32 VEC3 accessors.")
                view_index = accessor.get("bufferView")
                if not isinstance(view_index, int) or not 0 <= view_index < len(views):
                    raise ModalityAdapterError("glTF POSITION references an invalid bufferView.")
                view = views[view_index]
                buffer_index = view.get("buffer", 0)
                if not isinstance(buffer_index, int) or not 0 <= buffer_index < len(decoded_buffers):
                    raise ModalityAdapterError("glTF bufferView references an invalid buffer.")
                data = decoded_buffers[buffer_index]
                offset = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
                stride = int(view.get("byteStride", 12))
                count = accessor.get("count")
                if not isinstance(count, int) or count < 1 or count > 2_000_000 or stride < 12:
                    raise ModalityAdapterError("glTF POSITION count/stride is invalid or exceeds safety limits.")
                for index in range(count):
                    start = offset + index * stride
                    chunk = data[start:start + 12]
                    if len(chunk) != 12:
                        raise ModalityAdapterError("glTF POSITION accessor exceeds its embedded buffer.")
                    vertices.append(list(struct.unpack("<3f", chunk)))
        if not vertices:
            raise ModalityAdapterError("glTF contains no supported embedded float32 POSITION attributes.")
        coordinates = _finite_matrix(vertices, "glTF vertices")
        return {
            "coordinates": coordinates,
            "kind_ids": torch.zeros(1, len(vertices), dtype=torch.long),
        }
    except (ValueError, TypeError, KeyError, struct.error) as exc:
        if isinstance(exc, ModalityAdapterError):
            raise
        raise ModalityAdapterError(f"Invalid embedded glTF geometry: {exc}") from exc


def decode_midi(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    """Convert MIDI note/control events to a deterministic symbolic event stream."""
    try:
        import mido
    except ImportError as exc:
        raise ModalityAdapterError("MIDI decoding requires the music extra: pip install -e '.[music]'.") from exc
    try:
        midi = mido.MidiFile(file=io.BytesIO(sample.read_bytes()))
        events = []
        for track_index, track in enumerate(midi.tracks):
            absolute_ticks = 0
            for message in track:
                absolute_ticks += int(message.time)
                if message.is_meta:
                    if message.type in {"set_tempo", "time_signature", "key_signature"}:
                        events.append(f"T{track_index}:{absolute_ticks}:{message}")
                elif message.type in {"note_on", "note_off", "control_change", "program_change", "pitchwheel"}:
                    events.append(f"T{track_index}:{absolute_ticks}:{message}")
        if not events:
            raise ModalityAdapterError("MIDI contains no supported musical events.")
        text = "\n".join(events)
        return {"token_ids": torch.tensor(list(text.encode("utf-8")), dtype=torch.long).unsqueeze(0)}
    except ModalityAdapterError:
        raise
    except Exception as exc:
        raise ModalityAdapterError(f"MIDI parser rejected sample: {exc}") from exc


def decode_graph_json(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    payload = _json_object(sample)
    nodes = _finite_matrix(payload.get("node_features"), "node_features")
    edges = payload.get("edges")
    if not isinstance(edges, list):
        raise ModalityAdapterError("Graph JSON must contain an edges list.")
    for edge in edges:
        if not isinstance(edge, list) or len(edge) != 2 or any(
            not isinstance(index, int) or isinstance(index, bool) for index in edge
        ):
            raise ModalityAdapterError("Each graph edge must be a pair of integer node indices.")
        if any(index < 0 or index >= nodes.size(1) for index in edge):
            raise ModalityAdapterError("Graph edge references a node outside node_features.")
    edge_index = torch.tensor(edges, dtype=torch.long).reshape(1, len(edges), 2)
    return {"node_features": nodes, "edge_index": edge_index}



def decode_soundfile_audio(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    """Decode FLAC/Ogg/MP3 where the installed libsndfile build supports it."""
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ModalityAdapterError("Compressed audio decoding requires the audio extra: pip install -e '.[audio]'.") from exc
    try:
        values, sample_rate = sf.read(io.BytesIO(sample.read_bytes()), dtype="float32", always_2d=True)
    except Exception as exc:
        raise ModalityAdapterError(f"Audio decoder rejected sample: {exc}") from exc
    channels = values.shape[1]
    if channels not in (1, 2):
        raise ModalityAdapterError("Audio must contain one or two channels.")
    if sample.metadata.get("sample_rate_hz") != int(sample_rate):
        raise ModalityAdapterError("Audio sample rate differs from reviewed manifest metadata.")
    waveform = torch.frombuffer(bytearray(values.tobytes()), dtype=torch.float32)
    waveform = waveform.reshape(-1, channels).transpose(0, 1).unsqueeze(0)
    if channels == 2:
        waveform = waveform.mean(dim=1, keepdim=True)
    if int(sample_rate) != 16000:
        new_length = max(1, round(waveform.size(-1) * 16000 / int(sample_rate)))
        waveform = F.interpolate(waveform, size=new_length, mode="linear", align_corners=False)
    return {"waveform": waveform}


def decode_video(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    """Decode up to 16 sampled RGB frames with optional PyAV and Pillow."""
    try:
        import av
    except ImportError as exc:
        raise ModalityAdapterError("Video decoding requires the optional video extra: pip install -e '.[video]'.") from exc
    frames = []
    try:
        with av.open(io.BytesIO(sample.read_bytes()), mode="r") as container:
            stream = next((item for item in container.streams if item.type == "video"), None)
            if stream is None:
                raise ModalityAdapterError("Video container has no video stream.")
            total = int(stream.frames or 0)
            selected = set(round(index * (total - 1) / 15) for index in range(min(16, total))) if total > 1 else None
            for index, frame in enumerate(container.decode(video=0)):
                if selected is None:
                    if len(frames) >= 16:
                        break
                    take = True
                else:
                    take = index in selected
                if take:
                    image = frame.to_image().convert("RGB").resize((128, 128))
                    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
                    pixels = pixels.reshape(128, 128, 3).permute(2, 0, 1)
                    frames.append(pixels.to(dtype=torch.float32).div_(255.0))
                if selected is not None and index > max(selected):
                    break
    except ModalityAdapterError:
        raise
    except Exception as exc:
        raise ModalityAdapterError(f"Video decoder rejected sample: {exc}") from exc
    if len(frames) < 4:
        raise ModalityAdapterError("Video temporal-order learning requires at least four decoded frames.")
    return {"frames": torch.stack(frames, dim=0).unsqueeze(0)}


def decode_pcm_wav(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    if sample.media_type != "audio/wav":
        raise ModalityAdapterError("Built-in audio decoder currently supports PCM WAV only.")
    try:
        with wave.open(io.BytesIO(sample.read_bytes()), "rb") as handle:
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            sample_rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
            compression = handle.getcomptype()
    except (wave.Error, EOFError) as exc:
        raise ModalityAdapterError(f"Invalid WAV sample: {exc}") from exc
    if channels not in (1, 2) or sample_width not in (1, 2, 4) or compression != "NONE":
        raise ModalityAdapterError("WAV must be uncompressed PCM with 1-2 channels and 8/16/32-bit samples.")
    if sample_width == 1:
        values = [(item - 128) / 128.0 for item in frames]
    else:
        code = {2: "h", 4: "i"}[sample_width]
        values = [item / float(2 ** (sample_width * 8 - 1)) for item in array.array(code, frames)]
    if len(values) % channels:
        raise ModalityAdapterError("WAV sample data is not aligned to channel count.")
    if sample.metadata.get("sample_rate_hz") != sample_rate:
        raise ModalityAdapterError("WAV sample rate differs from reviewed manifest metadata.")
    waveform = torch.tensor(values, dtype=torch.float32).reshape(-1, channels).transpose(0, 1).unsqueeze(0)
    if channels == 2:
        waveform = waveform.mean(dim=1, keepdim=True)
    if sample_rate != 16000:
        new_length = max(1, round(waveform.size(-1) * 16000 / sample_rate))
        waveform = F.interpolate(waveform, size=new_length, mode="linear", align_corners=False)
    return {"waveform": waveform}


def decode_image(sample: VerifiedSample) -> dict[str, torch.Tensor]:
    """Decode JPEG/PNG/WebP with optional Pillow into normalised RGB pixels."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ModalityAdapterError(
            "Image decoding requires the optional vision extra: pip install -e '.[vision]'."
        ) from exc
    try:
        with Image.open(io.BytesIO(sample.read_bytes())) as image:
            original_size = image.size
            if sample.metadata.get("width") != original_size[0] or sample.metadata.get("height") != original_size[1]:
                raise ModalityAdapterError("Image dimensions differ from the reviewed manifest metadata.")
            image = image.convert("RGB").resize((128, 128))
            pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
            pixels = pixels.reshape(128, 128, 3).permute(2, 0, 1).unsqueeze(0)
            return {"pixels": pixels.to(dtype=torch.float32).div_(255.0)}
    except Exception as exc:
        raise ModalityAdapterError(f"Image decoder rejected sample: {exc}") from exc


class ModalityDecoderRegistry:
    """Allow only explicit decoder functions keyed by (modality, media_type)."""

    def __init__(self) -> None:
        self._decoders: dict[tuple[str, str], Decoder] = {}
        self.register_many(
            {"text", "code", "mathematics", "biological_sequences", "tool_traces", "documents"},
            {"text/plain", "text/markdown", "text/x-source-code", "application/x-latex",
             "text/turtle", "application/x-ndjson", "application/json"},
            decode_symbolic,
        )
        for media_type in ("image/jpeg", "image/png", "image/webp"):
            self.register("images", media_type, decode_image)
        self.register("documents", "application/pdf", decode_document)
        self.register(
            "documents",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            decode_document,
        )
        self.register("video", "video/mp4", decode_video)
        self.register("video", "video/webm", decode_video)
        self.register("video", "video/quicktime", decode_video)
        self.register("tables", "text/csv", decode_numeric_csv)
        self.register("tables", "application/json", decode_numeric_json)
        for modality in ("scientific_data", "sensor_timeseries", "geospatial"):
            self.register(modality, "text/csv", decode_numeric_csv)
            self.register(modality, "application/json", decode_numeric_json)
        self.register("geospatial", "application/geo+json", decode_geojson)
        for modality in ("spatial_motion", "robotics_actions"):
            self.register(modality, "application/json", decode_spatial_json)
        self.register("3d_geometry", "application/json", decode_spatial_json)
        self.register("3d_geometry", "model/obj", decode_obj_mesh)
        self.register("3d_geometry", "model/gltf+json", decode_gltf_embedded)
        self.register("music", "application/x-midi", decode_midi)
        self.register("graphs_knowledge", "application/json", decode_graph_json)
        for modality in ("audio", "speech", "music"):
            self.register(modality, "audio/wav", decode_pcm_wav)
            for media_type in ("audio/flac", "audio/mpeg", "audio/ogg"):
                self.register(modality, media_type, decode_soundfile_audio)

    def register(self, modality: str, media_type: str, decoder: Decoder) -> None:
        if not modality or not media_type or not callable(decoder):
            raise ValueError("modality, media_type and callable decoder are required.")
        key = (modality, media_type)
        if key in self._decoders:
            raise ValueError(f"A decoder is already registered for {key}.")
        self._decoders[key] = decoder

    def register_many(self, modalities: set[str], media_types: set[str], decoder: Decoder) -> None:
        for modality in sorted(modalities):
            for media_type in sorted(media_types):
                self.register(modality, media_type, decoder)

    def supports(self, modality: str, media_type: str) -> bool:
        return (modality, media_type) in self._decoders

    def decode(self, sample: VerifiedSample) -> dict[str, torch.Tensor]:
        decoder = self._decoders.get((sample.modality, sample.media_type))
        if decoder is None:
            raise ModalityAdapterError(
                f"No approved decoder is registered for {sample.modality}/{sample.media_type}. "
                "This sample must wait for a dedicated, tested format adapter."
            )
        tensors = decoder(sample)
        if not isinstance(tensors, dict) or not tensors:
            raise ModalityAdapterError("A modality decoder must return a non-empty tensor mapping.")
        if any(not isinstance(value, torch.Tensor) for value in tensors.values()):
            raise ModalityAdapterError("Decoder outputs must contain only torch tensors.")
        return tensors


def default_decoder_registry() -> ModalityDecoderRegistry:
    return ModalityDecoderRegistry()
