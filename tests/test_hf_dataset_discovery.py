from __future__ import annotations
from types import SimpleNamespace
import json
import sys
from aurora.hf_dataset_discovery import discover_hf_datasets

class FakeApi:
    def __init__(self,token=None): self.calls=[]
    def list_datasets(self,**kwargs):
        self.calls.append(kwargs)
        return [
            SimpleNamespace(id="org/open-data",sha="a"*40,cardData={"license":"apache-2.0"},gated=False,private=False,downloads=100,likes=5,tags=["audio"]),
            SimpleNamespace(id="org/unknown",sha="b"*40,cardData={},gated=False,private=False,downloads=10,likes=1,tags=[])
        ]

def test_discovery_finds_multiple_repos_per_lane_and_keeps_training_unauthorized(tmp_path,monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules,"huggingface_hub",SimpleNamespace(HfApi=FakeApi))
    config=tmp_path/"config.json"
    config.write_text(json.dumps({"lanes":[{"lane":"audio_speech","queries":["speech","ASR"]}]}))
    report=discover_hf_datasets(config,limit_per_query=5,max_per_lane=10)
    lane=report["lanes"][0]
    assert lane["candidate_count"]==2
    assert lane["training_candidate_count"]==1
    assert report["training_authorized"] is False
    assert report["payloads_downloaded"] is False

def test_discovery_handles_query_failures(tmp_path,monkeypatch):
    class BrokenApi:
        def __init__(self,token=None): pass
        def list_datasets(self,**kwargs): raise RuntimeError("offline")
    from types import SimpleNamespace
    monkeypatch.setitem(sys.modules,"huggingface_hub",SimpleNamespace(HfApi=BrokenApi))
    config=tmp_path/"config.json"
    config.write_text(json.dumps({"lanes":[{"lane":"music","queries":["music"]}]}))
    report=discover_hf_datasets(config)
    assert report["lanes"][0]["candidate_count"]==0
    assert report["lanes"][0]["query_errors"]
