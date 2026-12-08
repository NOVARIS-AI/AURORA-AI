"""Local evaluation for AURORA's native byte-level checkpoint; no network or training."""
from __future__ import annotations
import hashlib
import math
import platform
import resource
import time
from pathlib import Path
from typing import Any
import torch
from aurora import AuroraTransformer, ModelConfig
from aurora.benchmark_evidence import validate_benchmark_evidence

SUITES_PATH=Path("configs/aurora-benchmark-suites.json")

def sha256_file(path: str | Path) -> str:
    digest=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()

def peak_process_memory_mb() -> float:
    value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes.
    return float(value/(1024*1024 if platform.system()=="Darwin" else 1024))

@torch.inference_mode()
def evaluate_native_checkpoint(checkpoint_path: str | Path, data_path: str | Path,
        dataset_id: str, evaluation_permission: str, device_name: str="cpu",
        dataset_split: str="test", contamination_review: str="not_reviewed",
        max_tokens: int=100_000) -> dict[str,Any]:
    if not dataset_id.strip() or not evaluation_permission.strip():
        raise ValueError("dataset_id and explicit evaluation_permission are required.")
    if max_tokens<2:
        raise ValueError("max_tokens must be at least 2.")
    device=torch.device(device_name)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    checkpoint_path=Path(checkpoint_path); data_path=Path(data_path)
    checkpoint_hash=sha256_file(checkpoint_path)
    dataset_hash=sha256_file(data_path)
    raw=data_path.read_bytes()
    if not raw.strip():
        raise ValueError("Evaluation text is empty.")
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    if not isinstance(checkpoint,dict) or not isinstance(checkpoint.get("model_config"),dict) or not isinstance(checkpoint.get("model_state_dict"),dict):
        raise ValueError("Checkpoint must contain model_config and model_state_dict.")
    if checkpoint.get("training_data_sha256")==dataset_hash:
        raise ValueError("Evaluation file hash matches the checkpoint training data; use a separate held-out split.")
    config=ModelConfig.from_dict(checkpoint["model_config"])
    model=AuroraTransformer(config)
    model.load_state_dict(checkpoint["model_state_dict"],strict=True)
    model.to(device).eval()
    token_ids=torch.tensor(list(raw[:max_tokens]),dtype=torch.long)
    if token_ids.numel()<2:
        raise ValueError("Evaluation text must contain at least two bytes.")
    block=config.block_size
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    total_loss=0.0; total_tokens=0; first_batch_ms=None
    started=time.perf_counter()
    for start in range(0,token_ids.numel()-1,block):
        x=token_ids[start:start+block]
        y=token_ids[start+1:start+block+1]
        if x.numel()==0 or y.numel()!=x.numel():
            continue
        x=x.unsqueeze(0).to(device); y=y.unsqueeze(0).to(device)
        batch_start=time.perf_counter()
        _,loss=model(x,y)
        if first_batch_ms is None:
            if device.type=="cuda": torch.cuda.synchronize(device)
            first_batch_ms=(time.perf_counter()-batch_start)*1000
        assert loss is not None
        count=y.numel()
        total_loss+=float(loss.item())*count
        total_tokens+=count
    if device.type=="cuda": torch.cuda.synchronize(device)
    elapsed=max(time.perf_counter()-started,1e-9)
    mean_loss=total_loss/total_tokens
    perplexity=math.exp(min(mean_loss,80.0))
    hardware=(torch.cuda.get_device_name(device) if device.type=="cuda" else platform.processor() or platform.machine())+"; "+platform.platform()
    evidence={
      "suite_id":"aurora_byte_lm_eval","model_id":"aurora/native-byte-transformer",
      "model_revision":checkpoint_hash,"dataset_id":dataset_id,"dataset_revision":dataset_hash,
      "dataset_split":dataset_split,"hardware":hardware,
      "software_environment":f"Python {platform.python_version()}; PyTorch {torch.__version__}",
      "run_id":f"local-{checkpoint_hash[:12]}-{dataset_hash[:12]}",
      "test_count":total_tokens,"contamination_review":contamination_review,
      "evaluation_permission":evaluation_permission,
      "metrics":{"perplexity":perplexity,"tokens_per_second":total_tokens/elapsed,
        "time_to_first_batch_ms":float(first_batch_ms or 0.0),
        "peak_memory_mb":float(torch.cuda.max_memory_allocated(device)/(1024*1024) if device.type=="cuda" else peak_process_memory_mb())},
      "checkpoint_sha256":checkpoint_hash,"evaluation_data_sha256":dataset_hash,
      "training_data_sha256":checkpoint.get("training_data_sha256"),
      "training_performed":False,"weights_modified":False}
    return evidence
