"""End-to-end verified artifact -> decoder -> shared model forward pipeline."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
import torch
from aurora.multimodal_dataset import VerifiedSample
from aurora.multimodal_artifact_loader import ModalityArtifactDecoderRegistry, DecodedArtifact
from aurora.multimodal_model_bridge import MultimodalModelBridge, ModelForwardResult

class MultimodalPipelineError(ValueError):
    """Verified multimodal pipeline failed closed."""

@dataclass(frozen=True)
class PipelineReport:
    decoded_count: int
    forwarded_count: int
    by_modality: dict[str,int]
    by_split: dict[str,int]
    results: tuple[ModelForwardResult,...]

def run_verified_forward_pipeline(
    model: torch.nn.Module,
    samples: Iterable[VerifiedSample],
    *,
    decoder_registry: ModalityArtifactDecoderRegistry | None = None,
    model_bridge: MultimodalModelBridge | None = None,
    causal: bool = True,
) -> PipelineReport:
    """Decode and forward each verified sample; never performs optimizer updates."""
    if not isinstance(model,torch.nn.Module):
        raise MultimodalPipelineError("A torch model is required.")
    decoder=decoder_registry or ModalityArtifactDecoderRegistry()
    bridge=model_bridge or MultimodalModelBridge()
    results=[]
    by_modality={}
    by_split={}
    count=0
    for sample in samples:
        if not isinstance(sample,VerifiedSample):
            raise MultimodalPipelineError("Pipeline accepts only VerifiedSample records.")
        artifact: DecodedArtifact=decoder.decode(sample)
        result=bridge.forward(model,artifact,causal=causal)
        results.append(result)
        by_modality[sample.modality]=by_modality.get(sample.modality,0)+1
        by_split[sample.split]=by_split.get(sample.split,0)+1
        count+=1
    if not count:
        raise MultimodalPipelineError("At least one verified sample is required.")
    return PipelineReport(count,len(results),by_modality,by_split,tuple(results))
