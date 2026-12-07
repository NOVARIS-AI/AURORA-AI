"""Hash-verified disk artifact decoding for AURORA's 21 capability lanes."""
from __future__ import annotations
import csv, io, json, wave
from dataclasses import dataclass
from typing import Any, Callable, Mapping
import torch
from aurora.multimodal_dataset import VerifiedSample

class ArtifactDecodeError(ValueError):
    """Unsafe, unsupported, or malformed artifact."""

MODALITY_LANES = (
    "text_language", "code_software", "images_diagrams", "audio_speech",
    "video_motion", "three_d_spatial", "mathematics", "scientific_data",
    "biological_molecular", "geospatial", "sensors_timeseries",
    "robotics_actions", "haptics_touch", "structured_data", "documents",
    "music", "graphs_networks", "chemistry", "physics",
    "realtime_streaming", "long_context_memory",
)
MODALITY_TO_LANE = {
    "text":"text_language", "code":"code_software", "images":"images_diagrams",
    "image":"images_diagrams", "audio":"audio_speech", "speech":"audio_speech",
    "video":"video_motion", "3d_geometry":"three_d_spatial",
    "mathematics":"mathematics", "scientific_data":"scientific_data",
    "biological_sequences":"biological_molecular", "geospatial":"geospatial",
    "sensor_timeseries":"sensors_timeseries", "robotics_actions":"robotics_actions",
    "spatial_motion":"robotics_actions", "haptics":"haptics_touch",
    "tables":"structured_data", "documents":"documents", "music":"music",
    "graphs_knowledge":"graphs_networks", "chemistry":"chemistry", "physics":"physics",
    "realtime_streaming":"realtime_streaming", "long_context":"long_context_memory",
    "tool_traces":"code_software",
}

@dataclass(frozen=True)
class DecodedArtifact:
    sample_id: str
    source_id: str
    modality: str
    capability_lane: str
    split: str
    content_sha256: str
    tensors: Mapping[str, torch.Tensor]
    metadata: Mapping[str, Any]

Decoder = Callable[[bytes, VerifiedSample], Mapping[str, torch.Tensor]]

def _text(payload: bytes, sample: VerifiedSample):
    try: value = payload.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc: raise ArtifactDecodeError("Expected UTF-8 text.") from exc
    if not value.strip(): raise ArtifactDecodeError("Empty text payload.")
    return {"token_ids": torch.tensor(list(value.encode("utf-8")), dtype=torch.long).unsqueeze(0)}

def _biology(payload: bytes, sample: VerifiedSample):
    try: sequence = "".join(payload.decode("ascii").split()).upper()
    except UnicodeDecodeError as exc: raise ArtifactDecodeError("Sequence must be ASCII.") from exc
    alphabet = str(sample.metadata.get("alphabet", "ACDEFGHIKLMNPQRSTVWYBXZJUO*-"))
    if not alphabet or len(set(alphabet)) != len(alphabet): raise ArtifactDecodeError("Invalid declared alphabet.")
    lookup = {c:i for i,c in enumerate(alphabet)}
    if not sequence or set(sequence)-set(lookup): raise ArtifactDecodeError("Empty sequence or symbol outside declared alphabet.")
    return {"token_ids": torch.tensor([[lookup[c] for c in sequence]], dtype=torch.long)}

def _json_values(payload: bytes, sample: VerifiedSample):
    try: value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc: raise ArtifactDecodeError("Expected numeric JSON.") from exc
    if isinstance(value, dict): value = value.get("values", value.get("coordinates", value.get("data")))
    try: tensor = torch.tensor(value, dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError) as exc: raise ArtifactDecodeError("Expected rectangular numeric JSON array.") from exc
    if tensor.numel()==0 or tensor.ndim>3 or not torch.isfinite(tensor).all(): raise ArtifactDecodeError("Numeric JSON must be finite, non-empty, rank <= 3.")
    if tensor.ndim==1: tensor=tensor.unsqueeze(-1)
    if tensor.ndim==2: tensor=tensor.unsqueeze(0)
    return {"values":tensor}

def _csv_values(payload: bytes, sample: VerifiedSample):
    try:
        rows=list(csv.reader(io.StringIO(payload.decode("utf-8-sig"))))
        if len(rows)<2 or not rows[0]: raise ArtifactDecodeError("CSV requires header and data.")
        tensor=torch.tensor([[float(x) for x in row] for row in rows[1:]],dtype=torch.float32)
    except (UnicodeDecodeError,csv.Error,ValueError,RuntimeError) as exc: raise ArtifactDecodeError("CSV rows must be rectangular numeric values.") from exc
    if tensor.numel()==0 or not torch.isfinite(tensor).all(): raise ArtifactDecodeError("CSV tensor must be finite and non-empty.")
    return {"values":tensor.unsqueeze(0)}

def _numpy(payload: bytes, sample: VerifiedSample):
    try:
        import numpy as np
        obj=np.load(io.BytesIO(payload),allow_pickle=False)
        if isinstance(obj,np.lib.npyio.NpzFile):
            try: result={k:torch.from_numpy(obj[k].copy()) for k in obj.files}
            finally: obj.close()
        else: result={"values":torch.from_numpy(obj.copy())}
    except Exception as exc: raise ArtifactDecodeError("Invalid .npy/.npz; pickle is disabled.") from exc
    if not result: raise ArtifactDecodeError("Empty NumPy archive.")
    for name,t in result.items():
        if t.numel()==0 or t.dtype==torch.bool and t.ndim>4: raise ArtifactDecodeError(f"Invalid array {name}.")
        if t.is_floating_point() and not torch.isfinite(t).all(): raise ArtifactDecodeError(f"Non-finite array {name}.")
    return result

def _numeric_auto(payload: bytes, sample: VerifiedSample):
    # Recognize text containers first; optional NumPy is used only for NPY/NPZ.
    stripped = payload.lstrip()
    if stripped.startswith((b"{", b"[")):
        return _json_values(payload, sample)
    if b"," in payload[:4096] and bytes([10]) in payload[:4096]:
        return _csv_values(payload, sample)
    if payload.startswith(bytes([0x93]) + b"NUMPY") or payload.startswith(b"PK" + bytes([3, 4])):
        return _numpy(payload, sample)
    raise ArtifactDecodeError("Expected recognized numeric JSON, CSV, NPY or NPZ.")


def _image(payload: bytes, sample: VerifiedSample):
    try:
        from PIL import Image
        im=Image.open(io.BytesIO(payload)); im.load(); im=im.convert("RGB")
        pixels=torch.tensor(list(im.getdata()),dtype=torch.float32).view(im.height,im.width,3).permute(2,0,1)/255
        return {"pixels":pixels.unsqueeze(0)}
    except Exception as exc: raise ArtifactDecodeError("Valid image and Pillow are required.") from exc


def _wav(payload: bytes, sample: VerifiedSample):
    import struct
    try:
        with wave.open(io.BytesIO(payload),"rb") as f:
            channels,width,rate,count=f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes()
            raw=f.readframes(count)
        if channels<1 or rate<1 or width not in (1,2,3,4): raise ArtifactDecodeError("Unsupported PCM WAV format.")
        if width==1: values=[(x-128)/128.0 for x in raw]
        elif width==2:
            ints=struct.unpack("<"+"h"*(len(raw)//2),raw); values=[x/32768.0 for x in ints]
        elif width==4:
            ints=struct.unpack("<"+"i"*(len(raw)//4),raw); values=[x/2147483648.0 for x in ints]
        else:
            values=[]
            for i in range(0,len(raw),3):
                n=raw[i] | (raw[i+1]<<8) | (raw[i+2]<<16)
                if n & 0x800000: n-=0x1000000
                values.append(n/8388608.0)
        frames=[values[i:i+channels] for i in range(0,len(values),channels)]
        waveform=torch.tensor(frames,dtype=torch.float32).transpose(0,1).unsqueeze(0)
        return {"waveform":waveform,"sample_rate_hz":torch.tensor([rate],dtype=torch.long)}
    except ArtifactDecodeError: raise
    except Exception as exc: raise ArtifactDecodeError("Invalid PCM WAV payload.") from exc


class ModalityArtifactDecoderRegistry:
    """Reviewed decoder registry; missing codec handlers fail closed."""
    def __init__(self):
        self._decoders={}
        for m in ("text","code","documents","mathematics","tool_traces","realtime_streaming","long_context"): self.register(m,_text)
        self.register("biological_sequences",_biology)
        for m in ("tables","scientific_data","sensor_timeseries","geospatial","graphs_knowledge","chemistry","physics","3d_geometry","spatial_motion","robotics_actions","haptics"): self.register(m,_json_values)
        self.register("images",_image); self.register("image",_image)\n        self.register("video",_numeric_auto)
        for m in ("audio","speech","music"): self.register(m,_wav)
        for m in ("tables","scientific_data","sensor_timeseries","geospatial","graphs_knowledge","chemistry","physics","3d_geometry","spatial_motion","robotics_actions","haptics"): self.register(m,_numeric_auto,replace=True)
    def register(self,modality,decoder,*,replace=False):
        if modality not in MODALITY_TO_LANE: raise ArtifactDecodeError(f"Unknown modality {modality!r}.")
        if not callable(decoder): raise ArtifactDecodeError("Decoder must be callable.")
        if modality in self._decoders and not replace: raise ArtifactDecodeError(f"Decoder already registered for {modality}.")
        self._decoders[modality]=decoder
    @property
    def registered_modalities(self): return tuple(sorted(self._decoders))
    def decode(self,sample: VerifiedSample):
        if not isinstance(sample,VerifiedSample): raise ArtifactDecodeError("Only VerifiedSample inputs are accepted.")
        lane=MODALITY_TO_LANE.get(sample.modality)
        if lane is None: raise ArtifactDecodeError(f"Modality {sample.modality!r} is outside the 21-lane map.")
        decoder=self._decoders.get(sample.modality)
        if decoder is None: raise ArtifactDecodeError(f"No reviewed decoder registered for {sample.modality!r}.")
        tensors=decoder(sample.read_bytes(),sample)
        if not isinstance(tensors,Mapping) or not tensors: raise ArtifactDecodeError("Decoder returned no tensors.")
        for name,t in tensors.items():
            if not isinstance(name,str) or not isinstance(t,torch.Tensor) or t.numel()==0: raise ArtifactDecodeError("Decoder outputs must be named non-empty tensors.")
            if t.is_floating_point() and not torch.isfinite(t).all(): raise ArtifactDecodeError(f"Non-finite decoder output: {name}.")
        return DecodedArtifact(sample.sample_id,sample.source_id,sample.modality,lane,sample.split,
                               sample.content_sha256,dict(tensors),dict(sample.metadata))
