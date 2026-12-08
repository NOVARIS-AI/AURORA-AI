"""Metadata-only, multi-source Hugging Face dataset discovery for all AURORA lanes."""
from __future__ import annotations
import argparse,json,os
from datetime import datetime,timezone
from pathlib import Path
from typing import Any
from aurora.source_policy import classify_source_metadata

def _plain_card(card:Any)->dict[str,Any]:
    if card is None:return {}
    if isinstance(card,dict):return card
    if hasattr(card,"to_dict"):
        try:return card.to_dict()
        except Exception:pass
    if hasattr(card,"items"):
        try:return dict(card.items())
        except Exception:pass
    return {}

def _candidate(info:Any,query:str,source:str)->dict[str,Any]|None:
    repo_id=getattr(info,"id",None)
    if not isinstance(repo_id,str) or "/" not in repo_id:return None
    card=_plain_card(getattr(info,"cardData",None))
    license_claim=card.get("license")
    gated_value=getattr(info,"gated",False)
    gated=bool(gated_value) and str(gated_value).lower() not in {"false","none"}
    private=bool(getattr(info,"private",False))
    policy=classify_source_metadata(license_claim,"",gated=gated,private=private)
    return {"repo_id":repo_id,"hub_url":f"https://huggingface.co/datasets/{repo_id}",
        "revision":getattr(info,"sha",None),"license_claim":license_claim,
        "license_policy":policy,"training_candidate":bool(policy["training_candidate"]),
        "training_authorized":False,"gated":gated,"private":private,
        "downloads":getattr(info,"downloads",None),"likes":getattr(info,"likes",None),
        "tags":list(getattr(info,"tags",[]) or [])[:80],
        "discovered_by_query":query,"source":source}

def discover_hf_datasets(config_path:str|Path,limit_per_query:int=12,
                         max_per_lane:int=40,token:str|None=None)->dict[str,Any]:
    """Search many Hub repos per lane; never fetch dataset payloads."""
    from huggingface_hub import HfApi
    config=json.loads(Path(config_path).read_text(encoding="utf-8"))
    api=HfApi(token=token or os.environ.get("HF_TOKEN") or None)
    report={"schema_version":1,"created_at":datetime.now(timezone.utc).isoformat(),
        "discovery_mode":"metadata_only_huggingface_hub_search",
        "training_authorized":False,"training_started":False,"weights_changed":False,
        "payloads_downloaded":False,"lanes":[]}
    for lane in config.get("lanes",[]):
        found={};errors=[];seed_errors=[]
        for repo_id in lane.get("seed_repo_ids",[]):
            try:
                info=api.dataset_info(repo_id)
                item=_candidate(info,"curated_seed","curated_seed")
                if item:
                    preferred_config = lane.get("seed_configs", {}).get(repo_id)
                    if isinstance(preferred_config, str) and preferred_config:
                        item["config_name"] = preferred_config
                    elif isinstance(preferred_config, list):
                        configs = [value for value in preferred_config if isinstance(value, str) and value]
                        if configs:
                            item["config_names"] = configs
                    found[item["repo_id"]]=item
            except Exception as exc:
                seed_errors.append({"repo_id":repo_id,"error":f"{type(exc).__name__}: {str(exc)[:240]}"})
        for query in lane.get("queries",[]):
            try:
                items=api.list_datasets(search=query,limit=limit_per_query,full=True)
                for info in items:
                    item=_candidate(info,query,"huggingface_hub_search")
                    if item:
                        old=found.get(item["repo_id"])
                        if old is None or (item["revision"] and not old.get("revision")):
                            found[item["repo_id"]]=item
                if len(found)>=max_per_lane:break
            except Exception as exc:
                errors.append({"query":query,"error":f"{type(exc).__name__}: {str(exc)[:300]}"})
        candidates=sorted(found.values(),key=lambda x:(not x["training_candidate"],-(x.get("downloads") or 0),x["repo_id"]))[:max_per_lane]
        report["lanes"].append({"lane":lane["lane"],"queries":lane.get("queries",[]),
            "seed_repo_count":len(lane.get("seed_repo_ids",[])),
            "seed_errors":seed_errors,"candidate_count":len(candidates),
            "training_candidate_count":sum(1 for x in candidates if x["training_candidate"]),
            "query_errors":errors,"candidates":candidates})
    report["summary"]={"lanes_searched":len(report["lanes"]),
        "candidate_repositories":sum(x["candidate_count"] for x in report["lanes"]),
        "metadata_allowlisted_candidates":sum(x["training_candidate_count"] for x in report["lanes"]),
        "training_authorized":False}
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/aurora-hf-dataset-discovery.json")
    parser.add_argument("--output",default="reports/huggingface-dataset-discovery.json")
    parser.add_argument("--limit-per-query",type=int,default=12)
    parser.add_argument("--max-per-lane",type=int,default=40)
    args=parser.parse_args()
    if not 1<=args.limit_per_query<=50 or not 1<=args.max_per_lane<=200:
        parser.error("Limits must be 1-50 per query and 1-200 per lane.")
    report=discover_hf_datasets(args.config,args.limit_per_query,args.max_per_lane)
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\\n",encoding="utf-8")
    print(json.dumps(report["summary"],indent=2))

if __name__=="__main__":main()
