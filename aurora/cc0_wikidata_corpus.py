"""Build a bounded Wikidata CC0 structured-data corpus for AURORA text pretraining.

Only Wikidata main-namespace structured records explicitly marked CC0-1.0 are
accepted. This is an automated source-policy screen, not legal advice or
independent authentication of contributor authority or privacy rights.
"""
from __future__ import annotations
import hashlib,json,re
from datetime import datetime,timezone
from pathlib import Path
from typing import Any

WIKIDATA_LICENSE="CC0-1.0"
WIKIDATA_LICENSE_URL="https://creativecommons.org/publicdomain/zero/1.0/"
WIKIDATA_COPYRIGHT_URL="https://www.wikidata.org/wiki/Wikidata:Copyright"
WIKIDATA_SOURCE_URL="https://www.wikidata.org/wiki/"
MAX_RECORDS=1000
# Exclude statements whose predicates commonly identify individual people or
# describe personal biographies. This is conservative filtering, not a full
# privacy review.
PERSONAL_PROPERTIES={"P19","P20","P21","P22","P25","P26","P27","P3373","P40","P69","P106","P109","P119","P1340","P140","P157","P166","P3373","P451","P509","P551","P569","P570","P6379","P6886"}

def _entity_type_safe(record:dict[str,Any])->bool:
    found=False
    for row in record.get("statements",[]):
        if not isinstance(row,dict) or row.get("property")!="P31":continue
        found=True
        value=row.get("mainsnak",{}).get("datavalue",{}).get("value",{})
        if isinstance(value,dict) and value.get("id")=="Q5":return False
    return found

def _contains_contact_data(values:list[str])->bool:
    text=" ".join(values)
    return bool(re.search(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",text) or re.search(r"(?<!\w)(?:\+?\d[\d .()/-]{7,}\d)(?!\w)",text))

def _safe_statement(row:dict[str,Any])->dict[str,Any]|None:
    prop=row.get("property")
    if not isinstance(prop,str) or prop in PERSONAL_PROPERTIES:return None
    mainsnak=row.get("mainsnak")
    if not isinstance(mainsnak,dict):return None
    # Preserve structured values and qualifiers, but not reference payloads or
    # external source text. Bound serialized size to avoid oversized records.
    datavalue=mainsnak.get("datavalue",{})
    if isinstance(datavalue,dict) and datavalue.get("type") in {"string","monolingualtext"}:
        value=datavalue.get("value")
        candidate=value if isinstance(value,str) else value.get("text") if isinstance(value,dict) else None
        if isinstance(candidate,str) and _contains_contact_data([candidate]):return None
    result={"property":prop,"rank":row.get("rank"),"mainsnak":mainsnak,"qualifiers":row.get("qualifiers",{})}
    encoded=json.dumps(result,ensure_ascii=False,separators=(",",":"))
    if len(encoded)>3000:return None
    return result

def build_cc0_wikidata_corpus(source_jsonl:str|Path,output_root:str|Path,*,minimum_samples:int=12)->dict[str,Any]:
    source=Path(source_jsonl);root=Path(output_root)
    if not source.is_file():raise FileNotFoundError(source)
    if not 3<=minimum_samples<=MAX_RECORDS:raise ValueError("minimum_samples must be between 3 and 1000")
    records=[];seen=set();rejected={"wrong_source_or_license":0,"human_or_unknown_entity_type":0,"missing_text":0,"duplicate":0}
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():continue
        row=json.loads(line)
        if row.get("source")!="Wikidata" or row.get("license")!="CC0-1.0 for Wikidata structured data" or row.get("license_url")!=WIKIDATA_LICENSE_URL or not str(row.get("source_id","")).startswith("wikidata:"):
            rejected["wrong_source_or_license"]+=1;continue
        entity_id=row.get("entity_id")
        if not isinstance(entity_id,str) or not re.fullmatch(r"Q[1-9][0-9]*",entity_id):rejected["missing_text"]+=1;continue
        if entity_id in seen:rejected["duplicate"]+=1;continue
        seen.add(entity_id)
        if not _entity_type_safe(row):rejected["human_or_unknown_entity_type"]+=1;continue
        label=row.get("label");description=row.get("description")
        if not isinstance(label,str) or not label.strip() or not isinstance(description,str) or not description.strip():
            rejected["missing_text"]+=1;continue
        text_fields=[label,description]+[x for x in row.get("aliases",[]) if isinstance(x,str)]
        if _contains_contact_data(text_fields):
            rejected["missing_text"]+=1;continue
        statements=[clean for item in row.get("statements",[]) if isinstance(item,dict) for clean in [_safe_statement(item)] if clean]
        document={"source":"Wikidata","entity_id":entity_id,"label":label[:300],"description":description[:1000],"aliases":[x[:200] for x in row.get("aliases",[])[:20] if isinstance(x,str)],"statements":statements,"source_record_url":row.get("entity_url") or WIKIDATA_SOURCE_URL+entity_id,"license":"CC0-1.0"}
        content=(json.dumps(document,ensure_ascii=False,sort_keys=True,indent=2)+"\n").encode("utf-8")
        if len(content)<513:rejected["missing_text"]+=1;continue
        records.append((entity_id,str(row["source_id"]),content,document["source_record_url"],row.get("record_sha256"),row.get("retrieved_at")) )
    records.sort(key=lambda x:x[0])
    if len(records)<minimum_samples:raise ValueError(f"Only {len(records)} eligible records; need at least {minimum_samples}. Collect more Wikidata entities before corpus creation.")
    # Stable entity-level splits; no entity/source can cross splits.
    split_map={}
    for i,(entity_id,*_) in enumerate(records):
        split="test" if i%10==0 else "validation" if i%10==1 else "train"
        split_map[entity_id]=split
    samples=[];clearances=[]
    for entity_id,source_id,content,source_url,source_record_sha256,source_retrieved_at in records:
        split=split_map[entity_id];relative=f"samples/{split}/{entity_id}.json"
        path=root/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
        digest=hashlib.sha256(content).hexdigest();sample_id=f"wikidata-cc0-{entity_id}"
        samples.append({"sample_id":sample_id,"source_id":source_id,"content_sha256":digest,"path":relative,"split":split,"content_origin":"externally_authored","chatgpt_generated":False,"training_use":"model_training","source_url":source_url,"source_record_sha256":source_record_sha256,"source_retrieved_at":source_retrieved_at,"license":"CC0-1.0","privacy_screen":"human-entity exclusion and personal-property filter; not comprehensive"})
        clearances.append({"sample_id":sample_id,"source_id":source_id,"content_sha256":digest,"status":"approved_for_model_training","scope":"model_training","permission_basis":"Wikidata main-namespace structured data is designated CC0-1.0 under the official Wikidata copyright policy; automated source-policy allowlist only.","rights_holder_or_authority":"Wikidata contributor submissions under the project's CC0 dedication; authority statement recorded from official Wikidata policy, not independently authenticated.","license_or_permission_reference":"CC0-1.0; "+WIKIDATA_COPYRIGHT_URL,"reviewed_by":"AURORA automated CC0 source-policy v1 (not a human or legal review)","reviewed_at":datetime.now(timezone.utc).isoformat(),"evidence_urls":[WIKIDATA_COPYRIGHT_URL,WIKIDATA_LICENSE_URL,source_url],"automated_policy":"wikidata-main-namespace-cc0-v1","legal_clearance_certified":False})
    manifest={"schema_version":1,"purpose":"aurora_text_model_training","corpus_status":"automated_policy_screened_candidate_corpus","corpus_policy":"wikidata-main-namespace-cc0-v1","license":"CC0-1.0","samples":samples}
    rights={"schema_version":1,"purpose":"aurora_model_training","clearances":clearances,"policy_notice":"Automated CC0 source-policy assessment only. It matches official source policy and exact bytes but does not authenticate contributors, determine local legal questions, or certify privacy/publicity rights."}
    (root/"manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    (root/"rights-clearance.json").write_text(json.dumps(rights,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    counts={name:sum(x["split"]==name for x in samples) for name in ("train","validation","test")}
    report={"status":"candidate_corpus_built","sample_count":len(samples),"source_count":len({x["source_id"] for x in samples}),"split_counts":counts,"rejected":rejected,"license":"CC0-1.0","source":"Wikidata structured data only","training_approved_by_human":False,"automated_policy_receipts_created":True,"legal_clearance_certified":False,"training_started":False,"weights_updated":False,"minimum_record_bytes":513,"privacy_screen":"Conservative human-entity and selected personal-property exclusion; not comprehensive.","next_step":"Run scripts/validate_text_corpus.py against this exact corpus and receipt before any training."}
    (root/"corpus-build-report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return report
