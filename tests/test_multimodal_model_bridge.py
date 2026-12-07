import pytest
import torch
from aurora.multimodal_artifact_loader import DecodedArtifact, MODALITY_LANES
from aurora.multimodal_model_bridge import MultimodalModelBridge, ModelBridgeError

class FakeModel(torch.nn.Module):
    def __init__(self): super().__init__(); self.seen=None
    def forward(self,modality,inputs,causal=True):
        self.seen=(modality,inputs,causal)
        return {"hidden":next(iter(inputs.values())).float()}

def art(modality,tensors,lane="text_language"):
    return DecodedArtifact("s","src",modality,lane,"train","a"*64,tensors,{})

def test_bridge_represents_all_21_lanes_and_routes_text():
    b=MultimodalModelBridge(); m=FakeModel()
    assert b.capability_lanes==frozenset(MODALITY_LANES)
    result=b.forward(m,art("text",{"token_ids":torch.tensor([[1,2]])}))
    assert result.outputs["hidden"].shape==(1,2) and m.seen[0]=="text"

def test_structured_route_passes_numeric_values():
    b=MultimodalModelBridge(); m=FakeModel(); x=torch.ones(1,4,3)
    b.forward(m,art("chemistry",{"values":x},"chemistry"))
    assert m.seen[1]["values"] is x

def test_video_requires_real_decoded_frames():
    b=MultimodalModelBridge()
    with pytest.raises(ModelBridgeError,match="reviewed codec adapter"):
        b.forward(FakeModel(),art("video",{"values":torch.ones(1,2,3)},"video_motion"))

def test_graph_route_maps_node_features():
    b=MultimodalModelBridge(); m=FakeModel(); x=torch.ones(1,5,4)
    b.forward(m,art("graphs_knowledge",{"node_features":x},"graphs_networks"))
    assert m.seen[1]["node_features"] is x

def test_missing_route_fails_closed():
    b=MultimodalModelBridge(); b._routes.pop("text")
    with pytest.raises(ModelBridgeError,match="No reviewed model adapter"):
        b.forward(FakeModel(),art("text",{"token_ids":torch.tensor([[1]])}))
