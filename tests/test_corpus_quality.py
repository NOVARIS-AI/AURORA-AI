import json
from pathlib import Path
import hashlib
import pytest
from aurora.corpus_quality import audit_text_corpus

def _make(root: Path, values):
    rows=[]
    for i,(source,split,text) in enumerate(values):
        rel=f"samples/{split}/{i}.txt"
        path=root/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        raw=text.encode()
        path.write_bytes(raw)
        rows.append({"sample_id":str(i),"source_id":source,"split":split,"path":rel,"content_sha256":hashlib.sha256(raw).hexdigest()})
    manifest=root/"manifest.json"
    manifest.write_text(json.dumps({"samples":rows}),encoding="utf-8")
    return manifest

def test_audit_reports_exact_bytes_splits_and_small_corpus_warning(tmp_path):
    manifest=_make(tmp_path,[("a","train","x"*600),("b","validation","y"*700),("c","test","z"*800)])
    report=audit_text_corpus(manifest,tmp_path,context_bytes=512)
    assert report["valid_samples"]==3
    assert report["estimated_byte_tokens"]==2100
    assert report["documents_longer_than_context"]==3
    assert report["split_sample_counts"]=={"train":1,"validation":1,"test":1}
    assert report["training_suitability"]=="small_engineering_experiment_only"
    assert report["training_started"] is False

def test_audit_detects_hash_mismatch_without_reading_bad_content(tmp_path):
    manifest=_make(tmp_path,[("a","train","a"*600),("b","validation","b"*600),("c","test","c"*600)])
    row=json.loads(manifest.read_text())["samples"][0]
    (tmp_path/row["path"]).write_text("tampered",encoding="utf-8")
    report=audit_text_corpus(manifest,tmp_path)
    assert report["invalid_samples"]==1
    assert report["status"]=="audit_completed_with_invalid_rows"

def test_audit_rejects_empty_manifest(tmp_path):
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps({"samples":[]}))
    with pytest.raises(ValueError,match="must contain samples"):
        audit_text_corpus(manifest,tmp_path)


def test_audit_verifies_structured_metadata_sidecar_hash(tmp_path):
    manifest=_make(tmp_path,[("a","train","a"*600),("b","validation","b"*600),("c","test","c"*600)])
    rows=json.loads(manifest.read_text())
    sidecar=tmp_path/"metadata"/"a.json"
    sidecar.parent.mkdir(parents=True,exist_ok=True)
    sidecar.write_text(json.dumps({"source":"Wikidata","entity_id":"Q1"}),encoding="utf-8")
    rows["samples"][0]["metadata_record_path"]="metadata/a.json"
    rows["samples"][0]["metadata_record_sha256"]=hashlib.sha256(sidecar.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(rows),encoding="utf-8")
    report=audit_text_corpus(manifest,tmp_path)
    assert report["invalid_metadata_sidecars"]==0
    assert report["status"]=="audit_completed"


def test_audit_blocks_tampered_metadata_sidecar(tmp_path):
    manifest=_make(tmp_path,[("a","train","a"*600),("b","validation","b"*600),("c","test","c"*600)])
    rows=json.loads(manifest.read_text())
    sidecar=tmp_path/"metadata"/"a.json"
    sidecar.parent.mkdir(parents=True,exist_ok=True)
    sidecar.write_text(json.dumps({"source":"Wikidata","entity_id":"Q1"}),encoding="utf-8")
    rows["samples"][0]["metadata_record_path"]="metadata/a.json"
    rows["samples"][0]["metadata_record_sha256"]=hashlib.sha256(sidecar.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(rows),encoding="utf-8")
    sidecar.write_text('{"source":"tampered"}',encoding="utf-8")
    report=audit_text_corpus(manifest,tmp_path)
    assert report["invalid_metadata_sidecars"]==1
    assert report["status"]=="audit_completed_with_invalid_rows"
    assert report["training_suitability"]=="blocked_integrity_errors"
