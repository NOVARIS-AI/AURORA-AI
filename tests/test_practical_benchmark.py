import json
import pytest
from aurora.practical_benchmark import _input_device, _read_tasks, _render_prompt, _score

class ChatTokenizer:
    chat_template="present"
    def apply_chat_template(self,messages,tokenize,add_generation_prompt):
        assert messages==[{"role":"user","content":"Explain gravity."}]
        assert tokenize is False and add_generation_prompt is True
        return "rendered"
class PlainTokenizer:
    chat_template=None

def test_reads_full_practical_task_schema(tmp_path):
    p=tmp_path/"tasks.jsonl"
    p.write_text(json.dumps({"task_id":"a","category":"targeted","prompt":"Question","reference":["answer","accepted"],"match":"exact"})+"\n")
    row=_read_tasks(p)[0]
    assert row["references"]==["answer","accepted"] and row["category"]=="targeted"

def test_rejects_duplicate_ids(tmp_path):
    p=tmp_path/"tasks.jsonl"; row={"task_id":"a","category":"general","prompt":"Question","reference":"answer"}
    p.write_text(json.dumps(row)+"\n"+json.dumps(row)+"\n")
    with pytest.raises(ValueError,match="duplicate"): _read_tasks(p)

def test_rejects_missing_prompt(tmp_path):
    p=tmp_path/"tasks.jsonl"; p.write_text(json.dumps({"task_id":"a","category":"general","reference":"answer"})+"\n")
    with pytest.raises(ValueError,match="prompt"): _read_tasks(p)

def test_uses_chat_template():
    assert _render_prompt(ChatTokenizer(),"Explain gravity.")=="rendered"

def test_plain_prompt_fallback():
    assert _render_prompt(PlainTokenizer(),"Explain gravity.")=="Explain gravity."

def test_rejects_empty_file(tmp_path):
    p=tmp_path/"tasks.jsonl"; p.write_text("")
    with pytest.raises(ValueError,match="no tasks"): _read_tasks(p)

def test_score_supports_reference_lists_and_contains_mode(tmp_path):
    p=tmp_path/"tasks.jsonl"
    p.write_text("\n".join(json.dumps(row) for row in [
      {"task_id":"a","category":"targeted","prompt":"Q1","reference":["accepted","also accepted"]},
      {"task_id":"b","category":"general","prompt":"Q2","reference":"blue","match":"contains"}])+"\n")
    tasks=_read_tasks(p)
    report=_score(tasks,[{"task_id":"a","output":"ALSO ACCEPTED"},{"task_id":"b","output":"The answer is blue."}])
    assert report["overall"]["correct"]==2
    assert report["by_category"]["targeted"]["accuracy"]==1
    assert report["training_authorized"] is False

class FakeWeight:
    device = "cuda:0"
class FakeEmbeddings:
    weight = FakeWeight()
class ShardedModel:
    def get_input_embeddings(self):
        return FakeEmbeddings()

def test_input_device_uses_embedding_device_for_sharded_model():
    assert _input_device(ShardedModel()) == "cuda:0"

def test_input_device_falls_back_to_model_device():
    class LegacyModel:
        device = "cpu"
    assert _input_device(LegacyModel()) == "cpu"
