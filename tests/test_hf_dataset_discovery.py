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
    monkeypatch.setitem(sys.modules,"huggingface_hub",SimpleNamespace(HfApi=FakeApi))
    config=tmp_path/"config.json"
    config.write_text(json.dumps({"lanes":[{"lane":"audio_speech","queries":["speech","ASR"]}]}))
    report=discover_hf_datasets(config,limit_per_query=5,max_per_lane=10)
    lane=report["lanes"][0]
    assert lane["candidate_count"]==2
    assert lane["training_candidate_count"]==1
    assert report["training_authorized"] is False
    assert report["payloads_downloaded"] is False
    assert FakeApi().calls == []

def test_discovery_handles_query_failures(tmp_path,monkeypatch):
    class BrokenApi:
        def __init__(self,token=None): pass
        def list_datasets(self,**kwargs): raise RuntimeError("offline")
    monkeypatch.setitem(sys.modules,"huggingface_hub",SimpleNamespace(HfApi=BrokenApi))
    config=tmp_path/"config.json"
    config.write_text(json.dumps({"lanes":[{"lane":"music","queries":["music"]}]}))
    report=discover_hf_datasets(config)
    assert report["lanes"][0]["candidate_count"]==0
    assert report["lanes"][0]["query_errors"]

def test_discovery_uses_supported_list_datasets_arguments(tmp_path, monkeypatch):
    calls = []
    class StrictApi:
        def __init__(self, token=None): pass
        def list_datasets(self, *, search, limit, full):
            calls.append({"search": search, "limit": limit, "full": full})
            return []
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=StrictApi))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"lanes": [{"lane": "text_language", "queries": ["multilingual corpus"]}]}))
    report = discover_hf_datasets(config, limit_per_query=7, max_per_lane=10)
    assert report["lanes"][0]["query_errors"] == []
    assert calls == [{"search": "multilingual corpus", "limit": 7, "full": True}]

def test_discovery_preserves_preferred_config_for_curated_seed(tmp_path, monkeypatch):
    class SeedApi:
        def __init__(self, token=None): pass
        def dataset_info(self, repo_id):
            return SimpleNamespace(id=repo_id, sha="c"*40, cardData={"license":"cc-by-4.0"}, gated=False, private=False, downloads=1000, likes=10, tags=["audio"])
        def list_datasets(self, **kwargs): return []
    monkeypatch.setitem(sys.modules,"huggingface_hub",SimpleNamespace(HfApi=SeedApi))
    config=tmp_path/"config.json"
    config.write_text(json.dumps({"lanes":[{"lane":"audio_speech","queries":[],"seed_repo_ids":["google/fleurs"],"seed_configs":{"google/fleurs":"all"}}]}))
    report=discover_hf_datasets(config)
    candidate=report["lanes"][0]["candidates"][0]
    assert candidate["config_name"]=="all"

def test_discovery_normalizes_single_license_array_and_keeps_ordered_config_preferences(tmp_path, monkeypatch):
    class SeedApi:
        def __init__(self, token=None): pass
        def dataset_info(self, repo_id):
            return SimpleNamespace(id=repo_id, sha="d"*40, cardData={"license":["cc-by-4.0"]}, gated=False, private=False, downloads=500, likes=2, tags=["audio"])
        def list_datasets(self, **kwargs): return []
    monkeypatch.setitem(sys.modules,"huggingface_hub",SimpleNamespace(HfApi=SeedApi))
    config=tmp_path/"config.json"
    config.write_text(json.dumps({"lanes":[{"lane":"audio_speech","queries":[],"seed_repo_ids":["google/fleurs"],"seed_configs":{"google/fleurs":["yo_ng","ig_ng","ha_ng","en_us"]}}]}))
    report=discover_hf_datasets(config)
    candidate=report["lanes"][0]["candidates"][0]
    assert candidate["training_candidate"] is True
    assert candidate["config_names"]==["yo_ng","ig_ng","ha_ng","en_us"]
