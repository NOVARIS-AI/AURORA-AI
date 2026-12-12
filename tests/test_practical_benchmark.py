import json
import pytest
from aurora.practical_benchmark import _read_tasks, _render_prompt

class ChatTokenizer:
    chat_template="present"
    def apply_chat_template(self,messages,tokenize,add_generation_prompt):
        assert messages==[{"role":"user","content":"Explain gravity."}]
        assert tokenize is False and add_generation_prompt is True
        return "rendered"

class PlainTokenizer:
    chat_template=None

def test_reads_valid_tasks(tmp_path):
    p=tmp_path/"tasks.jsonl"; p.write_text(json.dumps({"task_id":"a","prompt":"Question"})+"\n")
    assert _read_tasks(p)[0]["task_id"]=="a"

def test_rejects_duplicate_ids(tmp_path):
    p=tmp_path/"tasks.jsonl"; row=json.dumps({"task_id":"a","prompt":"Question"})
    p.write_text(row+"\n"+row+"\n")
    with pytest.raises(ValueError,match="Duplicate"): _read_tasks(p)

def test_rejects_missing_prompt(tmp_path):
    p=tmp_path/"tasks.jsonl"; p.write_text(json.dumps({"task_id":"a"})+"\n")
    with pytest.raises(ValueError,match="prompt"): _read_tasks(p)

def test_uses_chat_template():
    assert _render_prompt(ChatTokenizer(),"Explain gravity.")=="rendered"

def test_plain_prompt_fallback():
    assert _render_prompt(PlainTokenizer(),"Explain gravity.")=="Explain gravity."

def test_rejects_empty_file(tmp_path):
    p=tmp_path/"tasks.jsonl"; p.write_text("")
    with pytest.raises(ValueError,match="no tasks"): _read_tasks(p)
