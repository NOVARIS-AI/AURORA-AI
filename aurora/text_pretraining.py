"""Rights-gated causal language-model pretraining with versioned AURORA tokenizers."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

from aurora.corpus_quality import audit_text_corpus
from aurora.scalable_model import AuroraScalableTransformer, ScalableModelConfig
from aurora.training_rights_gate import verify_training_rights
from aurora.tokenizer import ByteTokenizer, SentencePieceTokenizer


@dataclass(frozen=True)
class ByteStream:
    """Collection of source-isolated token sequences."""
    chunks: list[torch.Tensor]
    weights: list[float] | None = None

    def __post_init__(self) -> None:
        if self.weights is not None:
            if len(self.weights) != len(self.chunks):
                raise ValueError("ByteStream weights must match chunk count.")
            if any(not math.isfinite(float(weight)) or float(weight) <= 0 for weight in self.weights):
                raise ValueError("ByteStream weights must be finite and positive.")

    @property
    def numel(self) -> int:
        return sum(int(chunk.numel()) for chunk in self.chunks)


@dataclass(frozen=True)
class TextSample:
    sample_id: str
    source_id: str
    content_sha256: str
    path: Path
    split: str
    sampling_weight: float = 1.0

    def read_bytes(self) -> bytes:
        return self.path.read_bytes()


class TextPretrainingError(ValueError):
    pass


def load_corpus(manifest_path: str | Path, corpus_root: str | Path, *, tokenizer: Any | None = None) -> tuple[list[TextSample], dict[str, ByteStream]]:
    manifest_path = Path(manifest_path)
    root = Path(corpus_root).resolve()
    tokenizer = tokenizer or ByteTokenizer()
    tokenizer_name = getattr(tokenizer, "name", None)
    if tokenizer_name not in {"byte-v1", "sentencepiece-v1"}:
        raise TextPretrainingError("Only byte-v1 and sentencepiece-v1 tokenizers are supported.")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TextPretrainingError(f"Cannot read corpus manifest: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise TextPretrainingError("Unsupported text corpus manifest schema.")
    if payload.get("purpose") != "aurora_text_model_training":
        raise TextPretrainingError("Manifest purpose must be aurora_text_model_training.")
    if payload.get("corpus_status") not in {"rights_cleared_candidate_corpus", "automated_policy_screened_candidate_corpus"}:
        raise TextPretrainingError("Corpus is not explicitly marked as a rights-screened candidate corpus.")
    rows = payload.get("samples")
    if not isinstance(rows, list) or not rows:
        raise TextPretrainingError("Manifest must contain a non-empty samples list.")

    samples: list[TextSample] = []
    ids: set[str] = set()
    source_splits: dict[str, set[str]] = {}
    streams: dict[str, list[torch.Tensor]] = {"train": [], "validation": [], "test": []}
    stream_weights: dict[str, list[float]] = {"train": [], "validation": [], "test": []}
    for row in rows:
        if not isinstance(row, dict):
            raise TextPretrainingError("Each manifest sample must be an object.")
        sample_id, source_id = row.get("sample_id"), row.get("source_id")
        split, relative = row.get("split"), row.get("path")
        digest = row.get("content_sha256")
        if not all(isinstance(v, str) and v.strip() for v in (sample_id, source_id, split, relative, digest)):
            raise TextPretrainingError("Every sample needs sample_id, source_id, split, path and content_sha256.")
        if sample_id in ids:
            raise TextPretrainingError(f"Duplicate sample_id: {sample_id}.")
        ids.add(sample_id)
        if split not in streams:
            raise TextPretrainingError(f"Invalid split for {sample_id}: {split}.")
        if row.get("content_origin") != "externally_authored" or row.get("chatgpt_generated") is not False:
            raise TextPretrainingError(f"Sample {sample_id} must be externally authored and explicitly not ChatGPT-generated.")
        if row.get("training_use") != "model_training":
            raise TextPretrainingError(f"Sample {sample_id} is not declared for model_training.")
        sampling_weight = row.get("sampling_weight", 1.0)
        if isinstance(sampling_weight, bool) or not isinstance(sampling_weight, (int, float)) or not math.isfinite(float(sampling_weight)) or sampling_weight <= 0:
            raise TextPretrainingError(f"Sample {sample_id} has an invalid positive sampling_weight.")
        path = (root / relative).resolve()
        if root not in path.parents or not path.is_file():
            raise TextPretrainingError(f"Sample path escapes corpus root or is missing: {relative}.")
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != digest:
            raise TextPretrainingError(f"SHA-256 mismatch for sample {sample_id}.")
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TextPretrainingError(f"Sample {sample_id} is not valid UTF-8 text.") from exc
        if not decoded.strip():
            raise TextPretrainingError(f"Sample {sample_id} is empty.")
        # Keep document boundaries intact. byte-v1 can memory-map raw bytes;
        # SentencePiece encodes each document independently into token IDs.
        if tokenizer_name == "byte-v1":
            mapped = torch.from_file(str(path), shared=False, size=len(raw), dtype=torch.uint8)
        else:
            token_ids = tokenizer.encode(decoded)
            if not token_ids:
                raise TextPretrainingError(f"Tokenizer produced no tokens for sample {sample_id}.")
            if min(token_ids) < 0 or max(token_ids) >= int(tokenizer.vocab_size):
                raise TextPretrainingError(f"Tokenizer emitted an out-of-range ID for sample {sample_id}.")
            mapped = torch.tensor(token_ids, dtype=torch.long)
        streams[split].append(mapped)
        stream_weights[split].append(float(sampling_weight))
        source_splits.setdefault(source_id, set()).add(split)
        samples.append(TextSample(sample_id, source_id, digest, path, split, float(sampling_weight)))

    leakage = {source: sorted(splits) for source, splits in source_splits.items() if len(splits) != 1}
    if leakage:
        raise TextPretrainingError(f"Source leakage across train/validation/test splits: {dict(list(leakage.items())[:5])}.")
    empty = [name for name, items in streams.items() if not items]
    if empty:
        raise TextPretrainingError(f"Corpus needs non-empty train, validation and test splits; missing {empty}.")

    byte_streams: dict[str, ByteStream] = {}
    for split, chunks in streams.items():
        paired = [(chunk, weight) for chunk, weight in zip(chunks, stream_weights[split]) if chunk.numel() >= 2]
        usable = [item[0] for item in paired]
        usable_weights = [item[1] for item in paired]
        if not usable:
            raise TextPretrainingError(f"{split} split needs at least one sample with two or more UTF-8 bytes.")
        byte_streams[split] = ByteStream(usable, usable_weights)
    return samples, byte_streams


def _atomic_torch_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(payload, temp_name)
        os.replace(temp_name, destination)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _batch(stream: ByteStream, batch_size: int, block_size: int, device: torch.device, *, use_weights: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    eligible = [chunk for chunk in stream.chunks if chunk.numel() > block_size]
    if not eligible:
        longest = max((int(chunk.numel()) for chunk in stream.chunks), default=0)
        raise TextPretrainingError(
            f"Longest individual sample has {longest} bytes; block_size={block_size} "
            "requires at least block_size + 1 bytes in one sample. Add longer independently cleared text or reduce context."
        )
    eligible_indices = [index for index, chunk in enumerate(stream.chunks) if chunk.numel() > block_size]
    if stream.weights is None or not use_weights:
        chosen_indices = [random.choice(eligible_indices) for _ in range(batch_size)]
    else:
        eligible_weights = [stream.weights[index] for index in eligible_indices]
        chosen_indices = random.choices(eligible_indices, weights=eligible_weights, k=batch_size)
    chosen = [stream.chunks[index] for index in chosen_indices]
    starts = [random.randrange(int(chunk.numel()) - block_size) for chunk in chosen]
    x = torch.stack([chunk[start:start + block_size].to(dtype=torch.long) for chunk, start in zip(chosen, starts)]).to(device)
    y = torch.stack([chunk[start + 1:start + block_size + 1].to(dtype=torch.long) for chunk, start in zip(chosen, starts)]).to(device)
    return x, y


@torch.no_grad()
def evaluate(model: AuroraScalableTransformer, streams: dict[str, ByteStream], *, batch_size: int, block_size: int, device: torch.device, batches: int = 8) -> dict[str, float]:
    model.eval()
    results: dict[str, float] = {}
    for split in ("train", "validation"):
        losses = []
        for _ in range(batches):
            x, y = _batch(streams[split], batch_size, block_size, device, use_weights=False)
            _, loss = model(x, y)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite {split} evaluation loss.")
            losses.append(float(loss.item()))
        results[split] = sum(losses) / len(losses)
    model.train()
    return results


def train_text_model(
    *,
    config_path: str | Path,
    manifest_path: str | Path,
    corpus_root: str | Path,
    rights_report_path: str | Path,
    output_dir: str | Path,
    max_steps: int = 1000,
    eval_interval: int = 100,
    eval_batches: int = 8,
    batch_size: int = 1,
    block_size: int | None = None,
    gradient_accumulation: int = 32,
    learning_rate: float = 3e-4,
    min_learning_rate: float = 3e-5,
    warmup_steps: int = 100,
    weight_decay: float = 0.1,
    gradient_clip: float = 1.0,
    seed: int = 42,
    device_name: str = "auto",
    resume_from: str | Path | None = None,
    allow_small_corpus_experiment: bool = False,
    tokenizer_model_path: str | Path | None = None,
) -> dict[str, Any]:
    if min(max_steps, eval_interval, eval_batches, batch_size, gradient_accumulation) < 1:
        raise ValueError("Training step, evaluation, batch and accumulation values must be positive.")
    if learning_rate <= 0 or min_learning_rate <= 0 or min_learning_rate > learning_rate:
        raise ValueError("Learning-rate values are invalid.")
    config_payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    model_config = ScalableModelConfig.from_json(config_path)
    if model_config.tokenizer == "sentencepiece-v1":
        if tokenizer_model_path is None:
            raise TextPretrainingError("sentencepiece-v1 requires --tokenizer-model.")
        tokenizer = SentencePieceTokenizer(tokenizer_model_path)
        if tokenizer.vocab_size != model_config.vocab_size:
            raise TextPretrainingError(
                f"SentencePiece model has {tokenizer.vocab_size} pieces but model config expects {model_config.vocab_size}."
            )
        tokenizer_model_sha256 = hashlib.sha256(Path(tokenizer_model_path).read_bytes()).hexdigest()
    else:
        if tokenizer_model_path is not None:
            raise TextPretrainingError("--tokenizer-model is only valid when config tokenizer is sentencepiece-v1.")
        tokenizer = ByteTokenizer()
        tokenizer_model_sha256 = None
    training = config_payload.get("training", {})
    seed = int(training.get("seed", seed))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    samples, streams = load_corpus(manifest_path, corpus_root, tokenizer=tokenizer)
    rights_report = verify_training_rights(samples, rights_report_path)
    chosen_block = min(block_size or model_config.block_size, model_config.block_size)
    corpus_quality = audit_text_corpus(manifest_path, corpus_root, context_bytes=chosen_block)
    suitability = corpus_quality.get("training_suitability")
    if suitability == "blocked_integrity_errors":
        raise TextPretrainingError("Corpus quality audit found integrity errors; training is blocked.")
    if suitability == "small_engineering_experiment_only":
        if not allow_small_corpus_experiment:
            raise TextPretrainingError(
                "Corpus is too small for meaningful 70M pretraining (below 10 MB or fewer than 100 "
                "documents longer than the context). Use --allow-small-corpus-experiment only for "
                "an explicitly labelled smoke test of at most 20 optimizer steps."
            )
        if max_steps > 20:
            raise TextPretrainingError("Small-corpus engineering experiments are limited to 20 optimizer steps.")
    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else
                          "cpu" if device_name == "auto" else device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    for split, stream in streams.items():
        if not any(chunk.numel() > chosen_block for chunk in stream.chunks):
            longest = max((int(chunk.numel()) for chunk in stream.chunks), default=0)
            raise TextPretrainingError(
                f"{split} longest individual sample has {longest} tokens; chosen block size {chosen_block} "
                "needs at least block_size + 1 bytes in one sample. Set a smaller --block-size."
            )

    model = AuroraScalableTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=weight_decay
    )
    cuda_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_bf16 = cuda_bf16
    use_fp16 = device.type == "cuda" and not cuda_bf16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    best_validation = math.inf
    best_step = 0
    history: list[dict[str, float | int]] = []
    tokens_seen = 0
    start_step = 0
    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.is_file():
            raise TextPretrainingError(f"Resume checkpoint does not exist: {resume_path}")
        try:
            saved = torch.load(resume_path, map_location=device, weights_only=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise TextPretrainingError(f"Cannot safely load resume checkpoint: {exc}") from exc
        if saved.get("format") != "aurora-scalable-text-v1":
            raise TextPretrainingError("Resume checkpoint format is not supported.")
        if saved.get("model_config") != model_config.to_dict():
            raise TextPretrainingError("Resume checkpoint model configuration does not match this run.")
        if saved.get("tokenizer_model_sha256") != tokenizer_model_sha256:
            raise TextPretrainingError("Resume checkpoint tokenizer model hash does not match this run.")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        start_step = int(saved.get("step", 0))
        best_validation = float(saved.get("best_validation_loss", math.inf))
        best_step = int(saved.get("best_step", 0))
        history = list(saved.get("history", []))
        tokens_seen = int(saved.get("tokens_seen", 0))
        if start_step < 0 or start_step >= max_steps:
            raise TextPretrainingError("Resume checkpoint step must be less than requested max_steps.")
    start = time.perf_counter()
    model.train()

    for step in range(start_step + 1, max_steps + 1):
        if warmup_steps and step <= warmup_steps:
            lr = learning_rate * step / warmup_steps
        else:
            progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
            lr = min_learning_rate + 0.5 * (learning_rate - min_learning_rate) * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0
        for _ in range(gradient_accumulation):
            x, y = _batch(streams["train"], batch_size, chosen_block, device)
            autocast_dtype = torch.bfloat16 if use_bf16 else torch.float16
            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=use_bf16 or use_fp16):
                _, loss = model(x, y)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {step}; stopping without checkpoint promotion.")
            scaled_loss = loss / gradient_accumulation
            scaler.scale(scaled_loss).backward()
            accumulated_loss += float(loss.detach().item())
            tokens_seen += batch_size * chosen_block
        scaler.unscale_(optimizer)
        grad_norm = clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm at step {step}.")
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % eval_interval == 0 or step == max_steps:
            metrics = evaluate(model, streams, batch_size=batch_size, block_size=chosen_block, device=device, batches=eval_batches)
            record = {
                "step": step,
                "learning_rate": lr,
                "train_loss": accumulated_loss / gradient_accumulation,
                "validation_loss": metrics["validation"],
                "gradient_norm": float(grad_norm.item()),
                "tokens_seen": tokens_seen,
            }
            history.append(record)
            checkpoint_payload = {
                "format": "aurora-scalable-text-v1",
                "model_config": model_config.to_dict(),
                "tokenizer_model_sha256": tokenizer_model_sha256,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "step": step,
                "metrics": record,
                "seed": seed,
                "parameter_count": model.parameter_count(),
                "rights_receipt_status": rights_report["status"],
                "best_validation_loss": best_validation,
                "best_step": best_step,
                "tokens_seen": tokens_seen,
                "history": history,
            }
            if metrics["validation"] < best_validation:
                best_validation = metrics["validation"]
                best_step = step
                checkpoint_payload["best_validation_loss"] = best_validation
                checkpoint_payload["best_step"] = best_step
                _atomic_torch_save(checkpoint_payload, output / "aurora-70m-best.pt")
            _atomic_torch_save(checkpoint_payload, output / "aurora-70m-latest.pt")

    test_losses = []
    model.eval()
    with torch.no_grad():
        for _ in range(eval_batches):
            x, y = _batch(streams["test"], batch_size, chosen_block, device, use_weights=False)
            _, loss = model(x, y)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("Non-finite test loss.")
            test_losses.append(float(loss.item()))
    elapsed = time.perf_counter() - start
    report = {
        "schema_version": 1,
        "experiment": "AURORA_70M_TEXT_PRETRAINING_V2",
        "tokenizer": model_config.tokenizer,
        "tokenizer_vocab_size": model_config.vocab_size,
        "tokenizer_model_sha256": tokenizer_model_sha256,
        "status": "completed",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": "bf16" if use_bf16 else "fp16" if use_fp16 else "fp32",
        "parameters": model.parameter_count(),
        "sample_count": len(samples),
        "source_count": len({sample.source_id for sample in samples}),
        "sampling": {
            "weighted_document_sampling": True,
            "weight_field": "samples[].sampling_weight",
            "default_weight": 1.0,
            "train_document_weight_totals": {source: sum(sample.sampling_weight for sample in samples if sample.split == "train" and sample.source_id == source) for source in sorted({sample.source_id for sample in samples if sample.split == "train"})},
            "note": "Training windows are sampled from documents in proportion to their positive manifest sampling_weight; validation and test remain uniform unless separately weighted in the manifest."
        },
        "split_sample_counts": {split: sum(sample.split == split for sample in samples) for split in ("train", "validation", "test")},
        "rights_gate": rights_report,
        "corpus_quality": corpus_quality,
        "small_corpus_experiment": suitability == "small_engineering_experiment_only",
        "steps": max_steps,
        "resumed_from_step": start_step,
        "tokens_seen": tokens_seen,
        "block_size": chosen_block,
        "batch_size": batch_size,
        "gradient_accumulation": gradient_accumulation,
        "best_validation_loss": best_validation,
        "best_step": best_step,
        "final_test_loss": sum(test_losses) / len(test_losses),
        "elapsed_seconds": elapsed,
        "tokens_per_second": tokens_seen / elapsed if elapsed > 0 else None,
        "history": history,
        "checkpoint_best": "aurora-70m-best.pt",
        "checkpoint_latest": "aurora-70m-latest.pt",
        "capability_note": "A completed run on a small corpus is not proof of broad capability; use independent held-out benchmarks and multiple seeds."
    }
    (output / "training-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
