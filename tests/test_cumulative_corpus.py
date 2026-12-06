import hashlib, json
from pathlib import Path
from aurora.cumulative_corpus import merge_cumulative_corpus

def _pack(root: Path, sid: str, text: str):
    root.mkdir(parents=True)
    (root/"candidates").mkdir(); (root/"provenance").mkdir()
    raw=text.encode(); digest=hashlib.sha256(raw).hexdigest()
    (root/"candidates"/(sid+".txt")).write_bytes(raw)
    meta={"candidate_sample_id":sid,"content_sha256":digest}
    (root/"provenance"/(sid+".json")).write_text(json.dumps(meta))
    (root/"candidate-manifest.json").write_text(json.dumps({"samples":[{
      "sample_id":sid,"path":f"candidates/{sid}.txt","provenance_path":f"provenance/{sid}.json",
      "content_sha256":digest,"byte_count":len(raw),"training_approved":False
    }]}))

def test_merges_new_text_and_deduplicates_across_runs(tmp_path):
    old=tmp_path/"old"; new=tmp_path/"new"; shelves=tmp_path/"shelves"; out=tmp_path/"cumulative"
    _pack(old,"candidate-old","A"*250)
    _pack(new,"candidate-new","B"*260)
    shelves.mkdir()
    (shelves/"good.jsonl").write_text(json.dumps({"source_id":"g","content_sha256":"a"})+"\n")
    first=merge_cumulative_corpus(old,shelves,out)
    second=merge_cumulative_corpus(new,shelves,out)
    assert first["cumulative_candidate_count"]==1
    assert second["new_candidates_added"]==1
    assert second["cumulative_candidate_count"]==2
    assert second["cumulative_candidate_bytes"]==510
    assert len((out/"candidate-pack"/"candidates").glob("*.txt").__iter__().__next__().read_bytes()) in (250,260)
    assert second["training_approved"] is False

def test_duplicate_content_does_not_inflate_cumulative_corpus(tmp_path):
    a=tmp_path/"a"; b=tmp_path/"b"; shelves=tmp_path/"shelves"; out=tmp_path/"out"
    _pack(a,"candidate-a","same content "*30)
    _pack(b,"candidate-b","same content "*30)
    shelves.mkdir()
    merge_cumulative_corpus(a,shelves,out)
    report=merge_cumulative_corpus(b,shelves,out)
    assert report["new_candidates_added"]==0
    assert report["duplicate_candidates_skipped"]==1
    assert report["cumulative_candidate_count"]==1

def test_reclassification_moves_record_between_cumulative_shelves(tmp_path):
    pack=tmp_path/"pack"; shelves=tmp_path/"shelves"; out=tmp_path/"out"
    _pack(pack,"candidate-one","Z"*240)
    shelves.mkdir()
    identity={"source_id":"entity-1","content_sha256":"abc"}
    (shelves/"good.jsonl").write_text(json.dumps({**identity,"shelf":"good"})+"\\n")
    merge_cumulative_corpus(pack,shelves,out)
    (shelves/"good.jsonl").write_text("")
    (shelves/"bad.jsonl").write_text(json.dumps({**identity,"shelf":"bad"})+"\\n")
    report=merge_cumulative_corpus(pack,shelves,out)
    assert report["cumulative_shelf_counts"]["good"]==0
    assert report["cumulative_shelf_counts"]["bad"]==1
