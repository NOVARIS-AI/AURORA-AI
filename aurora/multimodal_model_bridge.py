"""Explicit bridge from verified decoded artifacts into AURORA model forwards."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Mapping, Any
import torch
from aurora.multimodal_artifact_loader import DecodedArtifact, MODALITY_LANES

class ModelBridgeError(ValueError):
    """Decoded artifact cannot be safely routed through the selected model."""

@dataclass(frozen=True)
class ModelForwardResult:
    sample_id: str
    source_id: str
    modality: str
    capability_lane: str
    split: str
    content_sha256: str
    outputs: Mapping[str, torch.Tensor]
    metadata: Mapping[str, Any]

InputBuilder = Callable[[DecodedArtifact], Mapping[str, torch.Tensor]]

def _identity(artifact):
    return dict(artifact.tensors)

def _structured(artifact):
    values=artifact.tensors.get("values")
    if values is None: raise ModelBridgeError("Structured input requires values tensor.")
    return {"values":values}

def _spatial(artifact):
    coordinates=artifact.tensors.get("coordinates",artifact.tensors.get("values"))
    if coordinates is None: raise ModelBridgeError("Spatial input requires coordinates or values.")
    kinds=artifact.tensors.get("kind_ids")
    if kinds is None: kinds=torch.zeros(coordinates.shape[:-1],dtype=torch.long,device=coordinates.device)
    return {"coordinates":coordinates,"kind_ids":kinds}

def _graph(artifact):
    nodes=artifact.tensors.get("node_features",artifact.tensors.get("values"))
    if nodes is None: raise ModelBridgeError("Graph input requires node_features or values.")
    result={"node_features":nodes}
    for key in ("adjacency_mask","edge_index"):
        if key in artifact.tensors: result[key]=artifact.tensors[key]
    return result

def _video(artifact):
    frames=artifact.tensors.get("frames")
    if frames is None: raise ModelBridgeError("Video needs a reviewed codec adapter emitting frames [B,T,C,H,W].")
    if frames.ndim!=5: raise ModelBridgeError("Video frames must be [B,T,C,H,W].")
    return {"frames":frames}

class MultimodalModelBridge:
    """Per-modality forward dispatch with explicit tensor contracts."""
    def __init__(self):
        self._routes={}
        for m in ("text","code","documents","mathematics","tool_traces","long_context"):
            self.register(m,m,_identity)
        self.register("biological_sequences","biological_sequences",_identity)
        self.register("images","images",_identity)
        for m in ("audio","speech","music"): self.register(m,m,_identity)
        self.register("video","video",_video)
        for m in ("tables","scientific_data","sensor_timeseries","geospatial","chemistry","physics","haptics"):
            self.register(m,m,_structured)
        for m in ("3d_geometry","spatial_motion","robotics_actions"): self.register(m,m,_spatial)
        self.register("graphs_knowledge","graphs_knowledge",_graph)
        self.capability_lanes=frozenset(MODALITY_LANES)

    def register(self,modality,model_modality,builder,*,replace=False):
        if not isinstance(modality,str) or not modality.strip() or not isinstance(model_modality,str) or not model_modality.strip():
            raise ModelBridgeError("Modality names must be non-empty.")
        if not callable(builder): raise ModelBridgeError("Input builder must be callable.")
        if modality in self._routes and not replace: raise ModelBridgeError(f"Route already exists for {modality}.")
        self._routes[modality]=(model_modality,builder)

    @property
    def registered_modalities(self): return tuple(sorted(self._routes))

    def forward(self,model,artifact,*,causal=True):
        if not isinstance(model,torch.nn.Module): raise ModelBridgeError("A torch model is required.")
        if not isinstance(artifact,DecodedArtifact): raise ModelBridgeError("Only DecodedArtifact inputs are accepted.")
        route=self._routes.get(artifact.modality)
        if route is None: raise ModelBridgeError(f"No reviewed model adapter for {artifact.modality!r}.")
        model_modality,builder=route
        inputs=builder(artifact)
        if not isinstance(inputs,Mapping) or not inputs: raise ModelBridgeError("Input adapter returned no tensors.")
        if any(not isinstance(v,torch.Tensor) or v.numel()==0 for v in inputs.values()):
            raise ModelBridgeError("Model inputs must be non-empty tensors.")
        try: outputs=model(model_modality,inputs,causal=causal)
        except (KeyError,ValueError,RuntimeError) as exc: raise ModelBridgeError(f"Forward failed for {artifact.modality}: {exc}") from exc
        if not isinstance(outputs,Mapping) or not outputs or any(not isinstance(v,torch.Tensor) for v in outputs.values()):
            raise ModelBridgeError("Model must return a non-empty mapping of tensors.")
        return ModelForwardResult(artifact.sample_id,artifact.source_id,artifact.modality,
            artifact.capability_lane,artifact.split,artifact.content_sha256,dict(outputs),dict(artifact.metadata))
