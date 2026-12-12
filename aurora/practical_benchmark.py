"""Inference-only runner for fixed Practical Track evaluation tasks."""
from __future__ import annotations
import hashlib, json, os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def _sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()

def _read_tasks(path: str | Path) -> list[dict[str, Any]]:
    from aurora.practical_eval import load_tasks
    source=Path(path)
    if not source.is_file(): raise ValueError(f"Evaluation task file does not exist: {source}")
    return load_tasks(source)

def _render_prompt(tokenizer: Any,prompt: str)->str:
    if getattr(tokenizer,"chat_template",None):
        return tokenizer.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True)
    return prompt

def _input_device(model: Any):
    """Return the device holding the input embeddings (works with sharded models)."""
    try:
        return model.get_input_embeddings().weight.device
    except (AttributeError, TypeError):
        return getattr(model,"device",None)

def _generate(model: Any,tokenizer: Any,prompt: str,max_new_tokens: int)->str:
    import torch
    encoded=tokenizer(_render_prompt(tokenizer,prompt),return_tensors="pt")
    device=_input_device(model)
    if device is not None: encoded={key:value.to(device) for key,value in encoded.items()}
    input_length=encoded["input_ids"].shape[1]
    with torch.inference_mode():
        generated=model.generate(**encoded,max_new_tokens=max_new_tokens,do_sample=False,
            pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(generated[0][input_length:],skip_special_tokens=True).strip()

def _score(tasks:list[dict[str,Any]],predictions:list[dict[str,str]])->dict[str,Any]:
    from aurora.practical_eval import score_task
    prediction_map={row["task_id"]:row["output"] for row in predictions}
    unknown=sorted(set(prediction_map)-{task["task_id"] for task in tasks})
    if unknown: raise ValueError(f"Predictions contain unknown task IDs: {unknown[:10]}")
    missing=sorted({task["task_id"] for task in tasks}-set(prediction_map))
    def metrics(rows):
        correct=sum(score_task(task,prediction_map[task["task_id"]]) for task in rows if task["task_id"] in prediction_map)
        count=len(rows)
        return {"tasks":count,"predictions_present":sum(task["task_id"] in prediction_map for task in rows),
                "correct":correct,"accuracy":round(correct/count,4) if count else 0.0}
    by_category=defaultdict(list)
    for task in tasks: by_category[task["category"]].append(task)
    return {"status":"complete" if not missing else "incomplete_predictions","overall":metrics(tasks),
            "by_category":{key:metrics(rows) for key,rows in sorted(by_category.items())},
            "missing_task_ids":missing,"missing_prediction_count":len(missing),
            "method":"aurora.practical_eval scoring: NFKC, casefold, whitespace, edge punctuation, optional contains",
            "training_authorized":False,"capability_claim":False}

def run_practical_benchmark(tasks_path:str|Path,model_id:str,predictions_path:str|Path,
                            report_path:str|Path,*,revision:str|None=None,
                            adapter_id:str|None=None,max_new_tokens:int=128)->dict[str,Any]:
    if not model_id.strip(): raise ValueError("A model ID or local model directory is required.")
    if not 1<=max_new_tokens<=4096: raise ValueError("max_new_tokens must be between 1 and 4096.")
    tasks_file=Path(tasks_path); tasks=_read_tasks(tasks_file)
    try:
        import torch,transformers
        from transformers import AutoModelForCausalLM,AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install benchmark dependencies with: pip install -e '.[practical-benchmark]'") from exc
    token=os.environ.get("HF_TOKEN") or None
    tokenizer=AutoTokenizer.from_pretrained(model_id,revision=revision,token=token,trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None: raise RuntimeError("Tokenizer has neither a pad token nor an EOS token.")
        tokenizer.pad_token=tokenizer.eos_token
    # Accelerate places layers on available CUDA devices when present and falls
    # back to CPU otherwise. The Kaggle notebook separately requires a GPU.
    model=AutoModelForCausalLM.from_pretrained(model_id,revision=revision,token=token,
        trust_remote_code=False,torch_dtype="auto",low_cpu_mem_usage=True,device_map="auto")
    if adapter_id:
        try: from peft import PeftModel
        except ImportError as exc: raise RuntimeError("Adapter loading requires PEFT; install practical-benchmark extras.") from exc
        model=PeftModel.from_pretrained(model,adapter_id,token=token)
    model.eval()
    predictions=[]
    for index,task in enumerate(tasks,1):
        predictions.append({"task_id":task["task_id"],"output":_generate(model,tokenizer,task["prompt"],max_new_tokens)})
        print(f"Generated {index}/{len(tasks)}: {task['task_id']}")
    predictions_file=Path(predictions_path); predictions_file.parent.mkdir(parents=True,exist_ok=True)
    predictions_file.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in predictions),encoding="utf-8")
    evaluation=_score(tasks,predictions)
    report_file=Path(report_path); report_file.parent.mkdir(parents=True,exist_ok=True)
    local_config=Path(model_id)/"config.json"
    report={"schema_version":1,"pipeline":"aurora_practical_benchmark_runner_v1","status":evaluation["status"],
      "model":{"model_id":model_id,"revision":revision,"adapter_id":adapter_id,
        "model_config_sha256":_sha256(local_config) if local_config.is_file() else None},
      "runtime":{"torch_version":torch.__version__,"transformers_version":transformers.__version__,
        "cuda_available":torch.cuda.is_available(),
        "cuda_device_name":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "input_device":str(_input_device(model)),
        "device_map":{str(key):str(value) for key,value in getattr(model,"hf_device_map",{}).items()},
        "max_new_tokens":max_new_tokens,
        "sampling":False,"generated_at":datetime.now(timezone.utc).isoformat()},
      "task_count":len(tasks),"predictions_count":len(predictions),"evaluation":evaluation,
      "predictions_file":str(predictions_file),"predictions_sha256":_sha256(predictions_file),
      "evaluation_tasks_sha256":_sha256(tasks_file),"training_authorized":False,"capability_claim":False,
      "weights_modified":False,"uploaded":False,
      "limitations":["Inference only; no training or weight updates.","Scores use the Practical Track exact/contains reference rubric, not a general factuality judge.",
        "Synthetic smoke tasks are pipeline fixtures, not representative capability evidence.",
        "Human rubric review remains necessary for open-ended quality assessment."]}
    report_file.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return report
