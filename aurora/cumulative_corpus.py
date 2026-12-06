"""Merge intake runs into a cumulative, provenance-preserving corpus cache."""
from __future__ import annotations
import argparse, hashlib, json, shutil
from pathlib import Path

SHELVES = ("good", "bad", "ugly")

def _read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

def _jsonl_rows(path: Path):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            yield row

def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

def merge_cumulative_corpus(candidate_pack: str | Path, shelves_dir: str | Path, output_dir: str | Path):
    incoming, shelves, out = Path(candidate_pack).resolve(), Path(shelves_dir), Path(output_dir)
    pack, texts, provenance = out / "candidate-pack", out / "candidate-pack/candidates", out / "candidate-pack/provenance"
    texts.mkdir(parents=True, exist_ok=True)
    provenance.mkdir(parents=True, exist_ok=True)
    old_manifest = _read_json(pack / "candidate-manifest.json", {"samples": []})
    new_manifest = _read_json(incoming / "candidate-manifest.json", {"samples": []})
    samples = {x["sample_id"]: x for x in old_manifest.get("samples", [])
               if isinstance(x, dict) and isinstance(x.get("sample_id"), str)}
    added = duplicate = byte_count = 0
    duplicate_path = pack / "duplicate-provenance.json"
    duplicate_rows = _read_json(duplicate_path, [])
    if not isinstance(duplicate_rows, list):
        duplicate_rows = []
    duplicate_keys = {(r.get("duplicate_source_id"), r.get("content_sha256"), r.get("duplicate_of_sample_id"))
                      for r in duplicate_rows if isinstance(r, dict)}

    for item in new_manifest.get("samples", []):
        if not isinstance(item, dict):
            continue
        sid, rel, meta = item.get("sample_id"), item.get("path"), item.get("provenance_path")
        if not all(isinstance(v, str) for v in (sid, rel, meta)) or not sid.startswith("candidate-"):
            continue
        src_text, src_meta = (incoming / rel).resolve(), (incoming / meta).resolve()
        if incoming not in src_text.parents or incoming not in src_meta.parents or not src_text.is_file() or not src_meta.is_file():
            continue
        raw = src_text.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != item.get("content_sha256") or len(raw) != item.get("byte_count"):
            continue
        match = next((x for x in samples.values() if x.get("content_sha256") == digest), None)
        if sid in samples or match is not None:
            duplicate += 1
            duplicate_of = (match or samples.get(sid, {})).get("sample_id", sid)
            row = {"duplicate_source_id": item.get("source_id"), "duplicate_of_sample_id": duplicate_of,
                   "content_sha256": digest, "source_url": item.get("source_url"),
                   "reason": "duplicate_content_across_collection_runs"}
            key = (row["duplicate_source_id"], digest, duplicate_of)
            if key not in duplicate_keys:
                duplicate_rows.append(row)
                duplicate_keys.add(key)
            continue
        shutil.copyfile(src_text, texts / (sid + ".txt"))
        shutil.copyfile(src_meta, provenance / (sid + ".json"))
        samples[sid] = {**item, "path": f"candidates/{sid}.txt",
                        "provenance_path": f"provenance/{sid}.json", "training_approved": False}
        added += 1
        byte_count += len(raw)

    ordered = sorted(samples.values(), key=lambda x: x["sample_id"])
    total_bytes = sum(int(x.get("byte_count", 0)) for x in ordered)
    manifest = {**new_manifest, "samples": ordered, "candidate_count": len(ordered),
                "total_candidate_bytes": total_bytes, "cumulative": True,
                "training_approved": False, "training_manifest_created": False,
                "training_splits_assigned": False, "training_started": False, "weights_changed": False,
                "note": "Cumulative preserve-first cache. Rights/privacy remain pending; no item is training-approved."}
    (pack / "candidate-manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    duplicate_rows.sort(key=lambda r: (str(r.get("duplicate_source_id")), str(r.get("content_sha256")),
                                      str(r.get("duplicate_of_sample_id"))))
    duplicate_path.write_text(json.dumps(duplicate_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    shelf_indexes = {shelf: {} for shelf in SHELVES}
    for shelf in SHELVES:
        for row in _jsonl_rows(out / "shelves" / f"{shelf}.jsonl") or ():
            shelf_indexes[shelf][(str(row.get("source_id", "unknown")), row.get("content_sha256"))] = row
    incoming_by_key = {}
    for shelf in SHELVES:
        for row in _jsonl_rows(shelves / f"{shelf}.jsonl") or ():
            incoming_by_key[(str(row.get("source_id", "unknown")), row.get("content_sha256"))] = (shelf, row)
    for key, (new_shelf, row) in incoming_by_key.items():
        for shelf in SHELVES:
            shelf_indexes[shelf].pop(key, None)
        shelf_indexes[new_shelf][key] = row

    shelf_counts = {}
    for shelf in SHELVES:
        keys = sorted(shelf_indexes[shelf], key=lambda k: (k[0], str(k[1])))
        _write_jsonl(out / "shelves" / f"{shelf}.jsonl", (shelf_indexes[shelf][k] for k in keys))
        shelf_counts[shelf] = len(keys)
    report = {"schema_version": 1, "cumulative": True, "new_candidates_added": added,
              "duplicate_candidates_skipped": duplicate, "cumulative_candidate_count": len(ordered),
              "cumulative_candidate_bytes": total_bytes, "new_candidate_bytes": byte_count,
              "duplicate_provenance_count": len(duplicate_rows), "cumulative_shelf_counts": shelf_counts,
              "training_approved": False, "training_started": False, "weights_changed": False,
              "persistence_note": "GitHub Actions cache plus 90-day workflow artifacts; GitHub may evict caches, so this is not permanent archival."}
    (out / "cumulative-corpus-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate-pack", required=True)
    p.add_argument("--shelves", required=True)
    p.add_argument("--output-dir", required=True)
    a = p.parse_args()
    print(json.dumps(merge_cumulative_corpus(a.candidate_pack, a.shelves, a.output_dir), indent=2))

if __name__ == "__main__":
    main()
