"""Merge each intake run into a bounded, provenance-preserving cumulative corpus cache."""
from __future__ import annotations
import argparse, hashlib, json, shutil
from pathlib import Path

SHELVES=("good","bad","ugly")

def _read_json(path: Path, default):
    if not path.is_file(): return default
    value=json.loads(path.read_text(encoding="utf-8"))
    return value

def merge_cumulative_corpus(candidate_pack: str|Path, shelves_dir: str|Path, output_dir: str|Path):
    incoming=Path(candidate_pack); shelves=Path(shelves_dir); out=Path(output_dir)
    pack=out/"candidate-pack"; texts=pack/"candidates"; provenance=pack/"provenance"
    texts.mkdir(parents=True,exist_ok=True); provenance.mkdir(parents=True,exist_ok=True)
    old_manifest=_read_json(pack/"candidate-manifest.json",{"samples":[]})
    new_manifest=_read_json(incoming/"candidate-manifest.json",{"samples":[]})
    samples={x["sample_id"]:x for x in old_manifest.get("samples",[]) if isinstance(x,dict) and x.get("sample_id")}
    added=0; duplicate=0; byte_count=0
    duplicate_path=pack/"duplicate-provenance.json"
    duplicate_rows=_read_json(duplicate_path,[])
    for item in new_manifest.get("samples",[]):
        if not isinstance(item,dict): continue
        sid=item.get("sample_id"); rel=item.get("path"); meta=item.get("provenance_path")
        if not isinstance(sid,str) or not sid.startswith("candidate-") or not isinstance(rel,str) or not isinstance(meta,str): continue
        src_text=(incoming/rel).resolve(); src_meta=(incoming/meta).resolve()
        if incoming.resolve() not in src_text.parents or incoming.resolve() not in src_meta.parents: continue
        if not src_text.is_file() or not src_meta.is_file(): continue
        raw=src_text.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
        if digest != item.get("content_sha256") or len(raw)!=item.get("byte_count"): continue
        dest_text=texts/(sid+".txt"); dest_meta=provenance/(sid+".json")
        match=next((x for x in samples.values() if x.get("content_sha256")==digest),None)
        if sid in samples or match is not None:
            duplicate+=1
            duplicate_rows.append({"duplicate_source_id":item.get("source_id"),"duplicate_of_sample_id":(match or samples.get(sid,{})).get("sample_id",sid),"content_sha256":digest,"source_url":item.get("source_url"),"reason":"duplicate_content_across_collection_runs"})
            continue
        shutil.copyfile(src_text,dest_text); shutil.copyfile(src_meta,dest_meta)
        saved={**item,"path":f"candidates/{sid}.txt","provenance_path":f"provenance/{sid}.json"}
        samples[sid]=saved; added+=1; byte_count+=len(raw)
    ordered=sorted(samples.values(),key=lambda x:x["sample_id"])
    total_bytes=sum(int(x.get("byte_count",0)) for x in ordered)
    manifest={**new_manifest,"samples":ordered,"candidate_count":len(ordered),
      "total_candidate_bytes":total_bytes,"cumulative":True,
      "training_approved":False,"training_manifest_created":False,
      "training_splits_assigned":False,"training_started":False,"weights_changed":False,
      "note":"Cumulative preserve-first cache. Every item remains rights/privacy pending and is not training-approved."}
    (pack/"candidate-manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    # Merge all shelves as one index so a later evidence update can move a
    # record between Good/Bad/Ugly instead of leaving stale copies behind.
    shelf_indexes={shelf:{} for shelf in SHELVES}
    for shelf in SHELVES:
        old_path=out/"shelves"/(shelf+".jsonl")
        if old_path.is_file():
            for line in old_path.read_text(encoding="utf-8").splitlines():
                try: row=json.loads(line)
                except json.JSONDecodeError: continue
                if isinstance(row,dict):
                    key=(str(row.get("source_id","unknown")),row.get("content_sha256"))
                    shelf_indexes[shelf][key]=row
    incoming_by_key={}
    for shelf in SHELVES:
        current=shelves/(shelf+".jsonl")
        if current.is_file():
            for line in current.read_text(encoding="utf-8").splitlines():
                try: row=json.loads(line)
                except json.JSONDecodeError: continue
                if isinstance(row,dict):
                    key=(str(row.get("source_id","unknown")),row.get("content_sha256"))
                    incoming_by_key[key]=(shelf,row)
    for key,(new_shelf,row) in incoming_by_key.items():
        for shelf in SHELVES:
            shelf_indexes[shelf].pop(key,None)
        shelf_indexes[new_shelf][key]=row
    shelf_counts={}
    for shelf in SHELVES:
        path=out/"shelves"/(shelf+".jsonl"); path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("w",encoding="utf-8") as handle:
            for key in sorted(shelf_indexes[shelf],key=lambda x:(x[0],str(x[1]))):
                handle.write(json.dumps(shelf_indexes[shelf][key],ensure_ascii=False,sort_keys=True)+"\\n")
        shelf_counts[shelf]=len(shelf_indexes[shelf])
    report={"schema_version":1,"cumulative":True,"new_candidates_added":added,
      "duplicate_candidates_skipped":duplicate,"cumulative_candidate_count":len(ordered),
      "cumulative_candidate_bytes":total_bytes,"new_candidate_bytes":byte_count,
      "cumulative_shelf_counts":shelf_counts,"training_approved":False,
      "training_started":False,"weights_changed":False,
      "persistence_note":"Stored in GitHub Actions cache and refreshed each successful run; cache eviction/retention is controlled by GitHub and is not permanent archival."}
    (out/"cumulative-corpus-report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate-pack",required=True); p.add_argument("--shelves",required=True); p.add_argument("--output-dir",required=True)
    a=p.parse_args(); print(json.dumps(merge_cumulative_corpus(a.candidate_pack,a.shelves,a.output_dir),indent=2))
if __name__=="__main__": main()
