"""Unified single-node training runtime for AURORA's modern dense candidate.

This first version intentionally supports the experimental SentencePiece +
ModernTransformer path. The byte-v1 trainer remains available unchanged.
"""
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
from typing import Any, Callable, Protocol

import torch
from torch.nn.utils import clip_grad_norm_

from aurora.corpus_quality import audit_text_corpus
from aurora.modern_transformer import AuroraModernTransformer, ModernTransformerConfig
from aurora.text_pretraining import TextSample, load_corpus
from aurora.training_rights_gate import verify_training_rights


class SentencePieceEncoder(Protocol):
    def encode(self, text: str, out_type: type = int) -> list[int]: ...


@dataclass(frozen=True)
class TokenStream:
    """One independently encoded document per chunk; documents never concatenate."""
    chunks: list[torch.Tensor]
    sampling_weights: list[float] | None = None

    @property
    def token_count(self) -> int:
        return sum(int(chunk.numel()) for chunk in self.chunks)


class UnifiedTrainingError(ValueError):
    """Raised when a foundation-model run cannot safely proceed."""


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def encode_samples(
    samples: list[TextSample], processor: SentencePieceEncoder,
    sampling_weights: dict[str, float] | None = None,
) -> dict[str, TokenStream]:
    """Encode each source document independently and preserve its split boundary."""
    chunks: dict[str, list[torch.Tensor]] = {"train": [], "validation": [], "test": []}
    weights: dict[str, list[float]] = {"train": [], "validation": [], "test": []}
    for sample in samples:
        try:
            text = sample.read_bytes().decode("utf-8")
            ids = processor.encode(text, out_type=int)
        except (UnicodeDecodeError, ValueError, RuntimeError) as exc:
            raise UnifiedTrainingError(f"Cannot tokenize sample {sample.sample_id}: {exc}") from exc
        if not isinstance(ids, list) or any(
            isinstance(token, bool) or not isinstance(token, int) or token < 0
            for token in ids
        ):
            raise UnifiedTrainingError(f"Tokenizer returned invalid token IDs for {sample.sample_id}.")
        if len(ids) < 2:
            continue
        weight = 1.0 if sampling_weights is None else sampling_weights.get(sample.sample_id, 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(float(weight)) or weight <= 0:
            raise UnifiedTrainingError(f"Invalid positive sampling weight for {sample.sample_id}.")
        chunks[sample.split].append(torch.tensor(ids, dtype=torch.long))
        weights[sample.split].append(float(weight))
    empty = [split for split, values in chunks.items() if not values]
    if empty:
        raise UnifiedTrainingError(f"Tokenizer produced no usable documents for splits: {empty}.")
    return {split: TokenStream(values, weights[split]) for split, values in chunks.items()}


def sample_token_batch(
    stream: TokenStream, *, batch_size: int, block_size: int,
    device: torch.device, generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    eligible_indices = [i for i, chunk in enumerate(stream.chunks) if chunk.numel() > block_size]
    eligible = [stream.chunks[i] for i in eligible_indices]
    if not eligible:
        longest = max((int(chunk.numel()) for chunk in stream.chunks), default=0)
        raise UnifiedTrainingError(
            f"Longest tokenized document has {longest} tokens; block_size={block_size} requires at least block_size + 1."
        )
    if stream.sampling_weights is not None:
        if len(stream.sampling_weights) != len(stream.chunks):
            raise UnifiedTrainingError("Document sampling weights do not align with token chunks.")
        probabilities = torch.tensor(
            [stream.sampling_weights[i] for i in eligible_indices], dtype=torch.double
        )
        if not torch.isfinite(probabilities).all() or torch.any(probabilities <= 0):
            raise UnifiedTrainingError("Document sampling weights must be finite and positive.")
        selected = torch.multinomial(probabilities, batch_size, replacement=True, generator=generator).tolist()
    else:
        selected = torch.randint(len(eligible), (batch_size,), generator=generator).tolist()
    pairs = []
    for index in selected:
        chunk = eligible[index]
        start = int(torch.randint(int(chunk.numel()) - block_size, (1,), generator=generator).item())
        pairs.append((chunk[start:start + block_size], chunk[start + 1:start + block_size + 1]))
    inputs = torch.stack([pair[0] for pair in pairs]).to(device)
    targets = torch.stack([pair[1] for pair in pairs]).to(device)
    return inputs, targets


def learning_rate_at_step(
    step: int, *, max_steps: int, warmup_steps: int,
    learning_rate: float, min_learning_rate: float,
) -> float:
    if step < 1 or max_steps < 1 or step > max_steps:
        raise ValueError("step must be within [1, max_steps].")
    if warmup_steps and step <= warmup_steps:
        return learning_rate * step / warmup_steps
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return min_learning_rate + 0.5 * (learning_rate - min_learning_rate) * (
        1 + math.cos(math.pi * progress)
    )


@torch.no_grad()
def evaluate_modern_model(
    model: AuroraModernTransformer, stream: TokenStream, *,
    batch_size: int, block_size: int, batches: int,
    device: torch.device, generator: torch.Generator,
) -> float:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    try:
        for _ in range(batches):
            inputs, targets = sample_token_batch(
                stream, batch_size=batch_size, block_size=block_size,
                device=device, generator=generator,
            )
            _, loss = model(inputs, targets)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("Non-finite validation/test loss.")
            losses.append(float(loss.item()))
    finally:
        model.train(was_training)
    return sum(losses) / len(losses)


def _atomic_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def train_modern_foundation_model(
    *,
    config_path: str | Path,
    tokenizer_model_path: str | Path,
    manifest_path: str | Path,
    corpus_root: str | Path,
    rights_report_path: str | Path,
    tokenizer_receipt_path: str | Path,
    output_dir: str | Path,
    max_steps: int = 1000,
    eval_interval: int = 100,
    eval_batches: int = 8,
    batch_size: int = 1,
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
    checkpoint_callback: Callable[[Path, bool, int], None] | None = None,
) -> dict[str, Any]:
    """Train the modern candidate with exact-sample rights and resumable checkpoints."""
    if min(max_steps, eval_interval, eval_batches, batch_size, gradient_accumulation) < 1:
        raise ValueError("Steps, evaluation batches, batch size and accumulation must be positive.")
    if not 0 <= warmup_steps < max_steps:
        raise ValueError("warmup_steps must be non-negative and less than max_steps.")
    if learning_rate <= 0 or min_learning_rate <= 0 or min_learning_rate > learning_rate:
        raise ValueError("Learning-rate values are invalid.")
    if weight_decay < 0 or gradient_clip <= 0:
        raise ValueError("weight_decay must be non-negative and gradient_clip positive.")
    config_payload = json.loads(Path(config_path).read_text(encoding="utf-8"))
    promotion = config_payload.get("promotion", {}) if isinstance(config_payload, dict) else {}
    if not isinstance(promotion, dict) or promotion.get("training_authorized") is not True:
        raise UnifiedTrainingError(
            "Modern candidate training is not authorized by its config; set promotion.training_authorized=true "
            "only after the model candidate, data rights, tokenizer and compute plan have been explicitly reviewed."
        )
    config = ModernTransformerConfig.from_json(config_path)
    if config.tokenizer == "byte-v1":
        raise UnifiedTrainingError("Modern candidate requires a separately versioned SentencePiece tokenizer.")
    tokenizer_path = Path(tokenizer_model_path)
    if not tokenizer_path.is_file():
        raise UnifiedTrainingError(f"SentencePiece model does not exist: {tokenizer_path}")
    samples, _ = load_corpus(manifest_path, corpus_root)
    training_samples = [sample for sample in samples if sample.split == "train"]
    if not training_samples:
        raise UnifiedTrainingError("No training-split samples were found.")
    rights_receipt = verify_training_rights(samples, rights_report_path)
    from aurora.tokenizer_research import verify_tokenizer_training_receipt
    try:
        tokenizer_receipt = verify_tokenizer_training_receipt(
            samples, manifest_path=manifest_path,
            rights_report_path=rights_report_path,
            model_path=tokenizer_path, receipt_path=tokenizer_receipt_path,
        )
    except (OSError, ValueError) as exc:
        raise UnifiedTrainingError(f"Tokenizer provenance verification failed: {exc}") from exc
    chosen_block = config.block_size
    corpus_audit = audit_text_corpus(manifest_path, corpus_root, context_bytes=chosen_block)
    suitability = corpus_audit.get("training_suitability")
    if suitability == "blocked_integrity_errors":
        raise UnifiedTrainingError("Corpus quality audit found integrity errors.")
    if suitability == "small_engineering_experiment_only":
        if not allow_small_corpus_experiment:
            raise UnifiedTrainingError(
                "Corpus is too small for meaningful pretraining; requires at least 10MB and 100 documents "
                "longer than the configured context. Explicit smoke tests are limited to 20 steps."
            )
        if max_steps > 20:
            raise UnifiedTrainingError("Small-corpus engineering experiments are limited to 20 steps.")

    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise UnifiedTrainingError("Install optional tokenizer support: pip install -e '.[tokenization]'") from exc
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    if processor.get_piece_size() != config.vocab_size:
        raise UnifiedTrainingError(
            f"Tokenizer vocabulary has {processor.get_piece_size()} entries; model config expects {config.vocab_size}."
        )
    tokenizer_sha = _sha256_file(tokenizer_path)
    manifest_sha = _sha256_file(manifest_path)
    manifest_payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    manifest_rows = manifest_payload.get("samples", [])
    sampling_weights: dict[str, float] = {}
    for row in manifest_rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str):
            raise UnifiedTrainingError("Prepared manifest contains a sample without sample_id.")
        weight = row.get("sampling_weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(float(weight)) or weight <= 0:
            raise UnifiedTrainingError(f"Invalid sampling_weight in manifest for {sample_id}.")
        sampling_weights[sample_id] = float(weight)
    streams = encode_samples(samples, processor, sampling_weights)
    for split, stream in streams.items():
        if not any(chunk.numel() > chosen_block for chunk in stream.chunks):
            raise UnifiedTrainingError(
                f"{split} split has no document longer than {chosen_block} tokenizer tokens."
            )

    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise UnifiedTrainingError("CUDA was requested but is unavailable.")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    model = AuroraModernTransformer(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, betas=(0.9, 0.95), weight_decay=weight_decay
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float | int]] = []
    best_validation = math.inf
    best_step = 0
    tokens_seen = 0
    start_step = 0

    training_config = {
        "max_steps": max_steps, "eval_interval": eval_interval,
        "eval_batches": eval_batches, "batch_size": batch_size,
        "gradient_accumulation": gradient_accumulation,
        "learning_rate": learning_rate, "min_learning_rate": min_learning_rate,
        "warmup_steps": warmup_steps, "weight_decay": weight_decay,
        "gradient_clip": gradient_clip, "seed": seed,
        "document_sampling": "manifest_weighted_with_replacement_v1",
    }
    if resume_from is not None:
        try:
            saved = torch.load(Path(resume_from), map_location=device, weights_only=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise UnifiedTrainingError(f"Cannot safely load checkpoint: {exc}") from exc
        if saved.get("format") != "aurora-modern-foundation-v2":
            raise UnifiedTrainingError("Unsupported modern foundation checkpoint format.")
        if saved.get("model_config") != config.to_dict():
            raise UnifiedTrainingError("Checkpoint model config differs from this run.")
        if saved.get("training_config") != training_config:
            raise UnifiedTrainingError("Checkpoint training hyperparameters differ from this run.")
        if saved.get("tokenizer_sha256") != tokenizer_sha or saved.get("manifest_sha256") != manifest_sha:
            raise UnifiedTrainingError("Checkpoint tokenizer or corpus manifest differs from this run.")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scaler.load_state_dict(saved.get("scaler_state_dict", {}))
        start_step = int(saved["step"])
        best_validation = float(saved["best_validation_loss"])
        best_step = int(saved["best_step"])
        tokens_seen = int(saved["tokens_seen"])
        history = list(saved["history"])
        if not 0 <= start_step < max_steps:
            raise UnifiedTrainingError("Resume checkpoint step must be less than max_steps.")
        generator.set_state(saved["batch_generator_state"])

    started = time.perf_counter()
    model.train()
    for step in range(start_step + 1, max_steps + 1):
        lr = learning_rate_at_step(
            step, max_steps=max_steps, warmup_steps=warmup_steps,
            learning_rate=learning_rate, min_learning_rate=min_learning_rate,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for _ in range(gradient_accumulation):
            inputs, targets = sample_token_batch(
                streams["train"], batch_size=batch_size, block_size=chosen_block,
                device=device, generator=generator,
            )
            dtype = torch.bfloat16 if use_bf16 else torch.float16
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_bf16 or use_fp16):
                _, loss = model(inputs, targets)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at step {step}.")
            scaler.scale(loss / gradient_accumulation).backward()
            total_loss += float(loss.detach().item())
            tokens_seen += batch_size * chosen_block
        scaler.unscale_(optimizer)
        grad_norm = clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite gradient norm at step {step}.")
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % eval_interval == 0 or step == max_steps:
            validation_loss = evaluate_modern_model(
                model, streams["validation"], batch_size=batch_size, block_size=chosen_block,
                batches=eval_batches, device=device, generator=generator,
            )
            record: dict[str, float | int] = {
                "step": step, "learning_rate": lr,
                "train_loss": total_loss / gradient_accumulation,
                "validation_loss": validation_loss,
                "gradient_norm": float(grad_norm.item()), "tokens_seen": tokens_seen,
            }
            history.append(record)
            if validation_loss < best_validation:
                best_validation, best_step = validation_loss, step
            checkpoint = {
                "format": "aurora-modern-foundation-v2",
                "model_config": config.to_dict(),
                "training_config": training_config,
                "scaler_state_dict": scaler.state_dict(),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "step": step, "best_validation_loss": best_validation,
                "best_step": best_step, "tokens_seen": tokens_seen,
                "history": history, "seed": seed,
                "tokenizer_sha256": tokenizer_sha, "manifest_sha256": manifest_sha,
                "rights_receipt_status": rights_receipt["status"],
                "tokenizer_receipt": tokenizer_receipt,
                "batch_generator_state": generator.get_state(),
            }
            latest_checkpoint = output / "aurora-modern-latest.pt"
            _atomic_save(checkpoint, latest_checkpoint)
            is_best_checkpoint = best_step == step
            if is_best_checkpoint:
                _atomic_save(checkpoint, output / "aurora-modern-best.pt")
            if checkpoint_callback is not None:
                checkpoint_callback(latest_checkpoint, is_best_checkpoint, step)

    test_loss = evaluate_modern_model(
        model, streams["test"], batch_size=batch_size, block_size=chosen_block,
        batches=eval_batches, device=device, generator=generator,
    )
    elapsed = time.perf_counter() - started
    report = {
        "schema_version": 1, "experiment": "AURORA_MODERN_FOUNDATION_PRETRAINING_V2",
        "status": "completed", "architecture": "RMSNorm_RoPE_GQA_SwiGLU",
        "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": "bf16" if use_bf16 else "fp16" if use_fp16 else "fp32",
        "parameters": model.parameter_count(), "sample_count": len(samples),
        "source_count": len({sample.source_id for sample in samples}),
        "split_sample_counts": {split: sum(s.split == split for s in samples) for split in ("train", "validation", "test")},
        "tokenizer_sha256": tokenizer_sha, "manifest_sha256": manifest_sha,
        "tokenizer_receipt": tokenizer_receipt,
        "rights_gate": rights_receipt, "corpus_quality": corpus_audit,
        "small_corpus_experiment": suitability == "small_engineering_experiment_only",
        "steps": max_steps, "resumed_from_step": start_step, "tokens_seen": tokens_seen,
        "context_tokens": chosen_block, "batch_size": batch_size,
        "gradient_accumulation": gradient_accumulation,
        "document_sampling": {
            "policy": "weighted_with_replacement" if any(w != 1.0 for w in streams["train"].sampling_weights or []) else "uniform",
            "train_document_count": len(streams["train"].chunks),
            "train_weight_sum": sum(streams["train"].sampling_weights or []),
            "note": "Weights are consumed only for training document selection. Validation and test sampling remain uniform.",
        },
        "best_validation_loss": best_validation, "best_step": best_step,
        "final_test_loss": test_loss, "elapsed_seconds": elapsed,
        "tokens_per_second": tokens_seen / elapsed if elapsed > 0 else None,
        "history": history, "checkpoint_best": "aurora-modern-best.pt",
        "checkpoint_latest": "aurora-modern-latest.pt",
        "training_note": "Single-node experimental trainer. Completed loss reduction is not proof of broad capability.",
    }
    (output / "training-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
