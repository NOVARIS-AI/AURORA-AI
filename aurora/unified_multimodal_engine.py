"""Unified multimodal optimizer engine with provenance-gated updates."""
from __future__ import annotations
import hashlib, os, tempfile
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
import torch
from aurora.multimodal_training import MultimodalObjectiveScheduler, MultimodalScheduleError, ObjectiveBatch, multimodal_optimizer_step


class UnifiedTrainingEngineError(ValueError):
    """Raised when a multimodal update fails its data or execution contract."""


_REQUIRED_APPROVALS = {
    "rights_status": "cleared", "privacy_status": "approved",
    "quality_status": "approved", "training_status": "approved",
    "safety_status": "approved",
}


def validate_training_provenance(batch: ObjectiveBatch) -> dict[str, str]:
    """Require source-isolated, train-split records with explicit approvals."""
    if not isinstance(batch, ObjectiveBatch):
        raise UnifiedTrainingEngineError("Every prepared item must be an ObjectiveBatch.")
    if not batch.training_approved:
        raise UnifiedTrainingEngineError(f"Batch {batch.family}/{batch.task} lacks training approval.")
    provenance = batch.provenance
    if not isinstance(provenance, Mapping):
        raise UnifiedTrainingEngineError("Batch provenance must be a mapping.")
    for key, expected in _REQUIRED_APPROVALS.items():
        if provenance.get(key) != expected:
            raise UnifiedTrainingEngineError(f"Training provenance requires {key}={expected!r}; optimizer update blocked.")
    if provenance.get("split") != "train":
        raise UnifiedTrainingEngineError("Only the train split may reach optimizer updates.")
    for key in ("sample_id", "source_id"):
        if not isinstance(provenance.get(key), str) or not provenance[key].strip():
            raise UnifiedTrainingEngineError(f"Training provenance requires a non-empty {key}.")
    digest = provenance.get("content_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise UnifiedTrainingEngineError("Training provenance requires a SHA-256 content hash.")
    try:
        int(digest, 16)
    except ValueError as exc:
        raise UnifiedTrainingEngineError("content_sha256 must be a hexadecimal SHA-256 digest.") from exc
    return {key: str(provenance[key]) for key in (
        "sample_id", "source_id", "content_sha256", "split", "rights_status",
        "privacy_status", "quality_status", "training_status", "safety_status")}


class UnifiedMultimodalTrainingEngine:
    """Shared-model update coordinator; modality-specific forward passes are injected."""
    CHECKPOINT_FORMAT = "aurora-unified-multimodal-engine-v1"

    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                 scheduler: MultimodalObjectiveScheduler, *, max_gradient_norm: float = 1.0):
        if not isinstance(model, torch.nn.Module) or not isinstance(optimizer, torch.optim.Optimizer):
            raise UnifiedTrainingEngineError("A torch model and optimizer are required.")
        if not isinstance(scheduler, MultimodalObjectiveScheduler):
            raise UnifiedTrainingEngineError("A MultimodalObjectiveScheduler is required.")
        if isinstance(max_gradient_norm, bool) or not isinstance(max_gradient_norm, (int, float)) or not torch.isfinite(torch.tensor(float(max_gradient_norm))) or max_gradient_norm <= 0:
            raise UnifiedTrainingEngineError("max_gradient_norm must be finite and positive.")
        self.model, self.optimizer, self.scheduler = model, optimizer, scheduler
        self.max_gradient_norm = float(max_gradient_norm)
        self.step_count = 0

    def prepare(self, raw_batches: Iterable[Any],
                prepare_batch: Callable[[torch.nn.Module, Any], ObjectiveBatch]) -> list[ObjectiveBatch]:
        if not callable(prepare_batch):
            raise UnifiedTrainingEngineError("prepare_batch must be callable.")
        prepared = [prepare_batch(self.model, raw) for raw in raw_batches]
        if not prepared:
            raise UnifiedTrainingEngineError("At least one raw modality batch is required.")
        for batch in prepared:
            validate_training_provenance(batch)
            if (batch.family, batch.task) not in self.scheduler.objectives:
                raise UnifiedTrainingEngineError(f"No registered objective for {batch.family}/{batch.task}.")
        return prepared

    def dry_run(self, batches: list[ObjectiveBatch]) -> dict[str, Any]:
        """Evaluate a loss without backward(), optimizer or weight updates."""
        if not isinstance(batches, list) or not batches:
            raise UnifiedTrainingEngineError("dry_run requires a non-empty batch list.")
        for batch in batches:
            validate_training_provenance(batch)
        was_training = self.model.training
        credits_before = dict(self.scheduler._credits)
        self.model.eval()
        try:
            with torch.no_grad():
                weighted_loss, result = self.scheduler.run_step(batches)
        finally:
            self.model.train(was_training)
            self.scheduler._credits = credits_before
        return {"status": "dry_run", "step": self.step_count, "family": result.family,
                "task": result.task, "raw_loss": float(result.loss.item()),
                "weighted_loss": float(weighted_loss.item()), "family_weight": result.weight,
                "metrics": dict(result.metrics), "optimizer_updated": False}

    def train_step(self, batches: list[ObjectiveBatch]) -> dict[str, Any]:
        """Perform one weighted-fair modality update on the shared model."""
        if not isinstance(batches, list) or not batches:
            raise UnifiedTrainingEngineError("train_step requires a non-empty batch list.")
        for batch in batches:
            validate_training_provenance(batch)
        self.model.train()
        try:
            report = multimodal_optimizer_step(self.scheduler, batches, self.optimizer,
                                               max_gradient_norm=self.max_gradient_norm)
        except (MultimodalScheduleError, RuntimeError) as exc:
            self.optimizer.zero_grad(set_to_none=True)
            raise UnifiedTrainingEngineError(f"Multimodal optimizer update aborted: {exc}") from exc
        self.step_count += 1
        return {"status": "updated", "step": self.step_count, "optimizer_updated": True, **report}

    def train_prepared(self, raw_batches: Iterable[Any],
                       prepare_batch: Callable[[torch.nn.Module, Any], ObjectiveBatch]) -> dict[str, Any]:
        return self.train_step(self.prepare(raw_batches, prepare_batch))

    def state_dict(self) -> dict[str, Any]:
        return {"format": self.CHECKPOINT_FORMAT, "step_count": self.step_count,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler": {"family_weights": dict(self.scheduler.family_weights),
                    "credits": dict(self.scheduler._credits),
                    "registered_objectives": [list(k) for k in self.scheduler.registered_objectives]},
                "max_gradient_norm": self.max_gradient_norm}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping) or state.get("format") != self.CHECKPOINT_FORMAT:
            raise UnifiedTrainingEngineError("Unsupported unified multimodal checkpoint format.")
        sched = state.get("scheduler")
        if not isinstance(sched, Mapping):
            raise UnifiedTrainingEngineError("Checkpoint is missing scheduler state.")
        expected = [list(k) for k in self.scheduler.registered_objectives]
        if sched.get("registered_objectives") != expected:
            raise UnifiedTrainingEngineError("Checkpoint objective registry differs from this engine.")
        if float(state.get("max_gradient_norm", -1)) != self.max_gradient_norm:
            raise UnifiedTrainingEngineError("Checkpoint gradient clipping setting differs.")
        if set(sched.get("family_weights", {})) != set(self.scheduler.family_weights):
            raise UnifiedTrainingEngineError("Checkpoint modality-family weights differ.")
        try:
            self.model.load_state_dict(state["model_state_dict"], strict=True)
            self.optimizer.load_state_dict(state["optimizer_state_dict"])
        except (KeyError, RuntimeError, ValueError) as exc:
            raise UnifiedTrainingEngineError(f"Checkpoint state is incompatible: {exc}") from exc
        credits = sched.get("credits", {})
        if set(credits) != set(self.scheduler.family_weights):
            raise UnifiedTrainingEngineError("Checkpoint scheduler credits are incomplete.")
        self.scheduler._credits = {str(k): float(v) for k, v in credits.items()}
        self.step_count = int(state.get("step_count", -1))
        if self.step_count < 0:
            raise UnifiedTrainingEngineError("Checkpoint step_count is invalid.")

    def save_checkpoint(self, path: str | Path, *, manifest_sha256: str) -> str:
        if not isinstance(manifest_sha256, str) or len(manifest_sha256) != 64:
            raise UnifiedTrainingEngineError("A manifest SHA-256 is required for checkpoint provenance.")
        try:
            int(manifest_sha256, 16)
        except ValueError as exc:
            raise UnifiedTrainingEngineError("manifest_sha256 must be hexadecimal.") from exc
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self.state_dict()
        payload["manifest_sha256"] = manifest_sha256
        fd, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
        os.close(fd)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, destination)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return hashlib.sha256(destination.read_bytes()).hexdigest()

    def resume_checkpoint(self, path: str | Path, *, manifest_sha256: str) -> None:
        try:
            checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise UnifiedTrainingEngineError(f"Cannot safely load checkpoint: {exc}") from exc
        if checkpoint.get("manifest_sha256") != manifest_sha256:
            raise UnifiedTrainingEngineError("Checkpoint corpus manifest hash differs from this run.")
        self.load_state_dict(checkpoint)
