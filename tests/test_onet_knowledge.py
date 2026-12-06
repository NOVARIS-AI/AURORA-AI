from __future__ import annotations

import json
from pathlib import Path

from aurora import onet_knowledge as onet


def test_compiles_occupation_profile_with_tasks_and_rights_provenance(tmp_path: Path, monkeypatch):
    payloads = {
        "occupation_data": {"row": [{"onetsoc_code": "15-1252.00", "title": "Software Developers", "description": "Research, design, and develop computer and network software or specialized utility programs."}]},
        "task_statements": {"row": [{"onetsoc_code": "15-1252.00", "task": "Analyze users' needs and design, develop, and modify software systems.", "task_id": "123"}]},
        "essential_skills": {"row": [{"onetsoc_code": "15-1252.00", "element_name": "Programming", "description": "Writing computer programs for various purposes."}]},
        "knowledge": {"row": [{"onetsoc_code": "15-1252.00", "element_name": "Computers and Electronics", "description": "Knowledge of circuit boards, processors, chips, electronic equipment, and computer hardware and software."}]},
        "work_activities": {"row": [{"onetsoc_code": "15-1252.00", "element_name": "Updating and Using Relevant Knowledge", "description": "Keeping up-to-date technically and applying new knowledge to the job."}]},
    }
    monkeypatch.setattr(onet, "_download_table", lambda name: (payloads[name], 100))
    monkeypatch.setattr(onet.time, "sleep", lambda _seconds: None)
    report = onet.collect_onet(tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "onet-knowledge.jsonl").read_text().splitlines()]
    assert report["records"] == 1
    assert "Software Developers" in rows[0]["content"]
    assert "Analyze users" in rows[0]["content"]
    assert rows[0]["license"] == "CC-BY-4.0"
    assert rows[0]["geographic_scope"] == "United States"
    assert rows[0]["training_approved"] is False
    assert rows[0]["metadata_only"] is False


def test_handles_missing_table_without_claiming_full_coverage(tmp_path: Path, monkeypatch):
    def fake(name):
        if name == "task_statements":
            raise OSError("temporary unavailable")
        if name == "occupation_data":
            return ({"row": [{"onetsoc_code": "99-9999.00", "title": "Example", "description": "An extended occupation description with enough explanatory text to exceed the minimum candidate length and confirm that partial official-source retrieval is preserved without falsely claiming full database coverage."}]}, 100)
        return ({"row": []}, 100)
    monkeypatch.setattr(onet, "_download_table", fake)
    monkeypatch.setattr(onet.time, "sleep", lambda _seconds: None)
    report = onet.collect_onet(tmp_path)
    assert report["records"] == 1
    assert report["errors"]
    assert report["training_started"] is False


def test_rejects_non_table_payload_without_claiming_success(tmp_path: Path, monkeypatch):
    def fake(_name):
        raise ValueError("unexpected schema")
    monkeypatch.setattr(onet, "_download_table", fake)
    monkeypatch.setattr(onet.time, "sleep", lambda _seconds: None)
    report = onet.collect_onet(tmp_path)
    assert report["records"] == 0
    assert report["full_text_fetched"] is False
    assert len(report["errors"]) == len(onet.TABLES)
