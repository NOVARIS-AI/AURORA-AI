"""End-to-end preflight and explicitly launched multimodal experiment orchestration."""
from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import torch

from aurora.config import ModelConfig
from aurora.modality_adapters import ModalityDecoderRegistry, default_decoder_registry
from aurora.multimodal_dataset import VerifiedSample, load_verified_dataset
from aurora.multimodal_system import AuroraMultimodalSystem
from aurora.multimodal_tasks import compute_modality_loss, make_patch_mask, make_video_order_variants
from aurora.training_loop import fit
from aurora.training_rights_gate import TrainingRightsGateError, verify_training_rights


class MultimodalExperimentError(RuntimeError):
    """Raised when a real multimodal experiment is not ready or cannot complete."""


def _balanced_sample_order(samples: list[VerifiedSample], seed: int) -> list[VerifiedSample]:
    """Give every modality equal presentations in a deterministic epoch.
    Smaller modality groups are cycled and may be oversampled.
    """
    grouped: dict[str, list[VerifiedSample]] = {}
    for sample in samples:
        grouped.setdefault(sample.modality, []).append(sample)
    if not grouped:
        return []
    rng = random.Random(seed)
    for group in grouped.values():
        rng.shuffle(group)
    target = max(len(group) for group in grouped.values())
    schedules: dict[str, list[VerifiedSample]] = {}
    for modality, group in grouped.items():
        source_counts = Counter(getattr(sample, "source_id", getattr(sample, "sample_id", str(id(sample)))) for sample in group)
        weights: list[float] = []
        for sample in group:
            source_id = getattr(sample, "source_id", getattr(sample, "sample_id", str(id(sample))))
            metadata = getattr(sample, "metadata", {})
            explicit = metadata.get("sampling_weight", 1.0)
            if isinstance(explicit, bool) or not isinstance(explicit, (int, float)) or not math.isfinite(float(explicit)) or explicit <= 0:
                raise MultimodalExperimentError(
                    f"Sample {getattr(sample, 'sample_id', '<unknown>')} has an invalid positive sampling_weight."
                )
            # Square-root inverse-frequency source correction reduces dominance
            # by large source groups without forcing equal source shares.
            weights.append(float(explicit) * (max(source_counts.values()) / source_counts[source_id]) ** 0.5)
        schedules[modality] = rng.choices(group, weights=weights, k=target)
    order: list[VerifiedSample] = []
    for index in range(target):
        round_items = [schedules[name][index] for name in sorted(schedules)]
        rng.shuffle(round_items)
        order.extend(round_items)
    return order

def _sampling_diagnostics(samples: list[VerifiedSample]) -> dict[str, Any]:
    """Describe per-modality sample presentations and any oversampling."""
    counts = Counter(sample.modality for sample in samples)
    if not counts:
        return {"policy": "equal_sample_presentations_per_modality", "modalities": {}}
    target = max(counts.values())
    return {
        "policy": "equal_sample_presentations_per_modality",
        "presentations_per_modality_per_epoch": target,
        "modalities": {
            name: {
                "unique_samples": count,
                "presentations_per_epoch": target,
                "oversampling_factor": round(target / count, 4),
                "will_repeat_samples": count < target,
                "source_groups": len({getattr(sample, "source_id", getattr(sample, "sample_id", str(id(sample)))) for sample in samples if sample.modality == name}),
            }
            for name, count in sorted(counts.items())
        },
        "warning": (
            "Oversampling balances presentation counts, not information content; "
            "repeated minority samples do not create new knowledge."
        ),
    }


def _prepare_sample(
    sample: VerifiedSample,
    registry: ModalityDecoderRegistry,
    *,
    block_size: int,
    patch_size: int,
    seed: int,
) -> Iterable[dict[str, Any]]:
    inputs = registry.decode(sample)
    modality = sample.modality
    if modality in {"text", "documents", "code", "mathematics", "biological_sequences", "tool_traces"}:
        tokens = inputs["token_ids"][:, : block_size + 1]
        if tokens.size(1) < 2:
            raise MultimodalExperimentError(f"Sample {sample.sample_id} is too short for next-token learning.")
        yield {"modality": modality, "inputs": {"token_ids": tokens}}
        return
    if modality == "images":
        pixels = inputs["pixels"]
        patch_count = (pixels.size(-2) // patch_size) * (pixels.size(-1) // patch_size)
        if patch_count + 1 > block_size:
            raise MultimodalExperimentError(
                f"Image sample {sample.sample_id} needs block_size >= {patch_count + 1}."
            )
        mask_seed = int(hashlib.sha256(f"{sample.sample_id}:{seed}".encode()).hexdigest()[:8], 16)
        mask = make_patch_mask(1, patch_count, seed=mask_seed, device=pixels.device)
        yield {"modality": modality, "inputs": {"pixels": pixels, "patch_mask": mask}}
        return
    if modality == "video":
        frames = inputs["frames"][:, :block_size]
        for variant in make_video_order_variants(frames):
            yield {"modality": modality, "inputs": variant}
        return
    if modality == "music" and "token_ids" in inputs:
        tokens = inputs["token_ids"][:, : block_size + 1]
        if tokens.size(1) < 2:
            raise MultimodalExperimentError(f"MIDI sample {sample.sample_id} is too short for event-token learning.")
        yield {"modality": modality, "inputs": {"token_ids": tokens}}
        return
    if modality in {"audio", "speech", "music"}:
        waveform = inputs["waveform"]
        hop = 320
        maximum = block_size * hop
        length = min(waveform.size(-1), maximum)
        length = (length // hop) * hop
        if length < 2 * hop:
            raise MultimodalExperimentError(f"Audio sample {sample.sample_id} is too short for next-chunk learning.")
        yield {"modality": modality, "inputs": {"waveform": waveform[:, :, :length]}}
        return
    if modality in {"tables", "scientific_data", "sensor_timeseries", "geospatial"}:
        values = inputs["values"][:, : block_size + 1]
        if values.size(1) < 2:
            raise MultimodalExperimentError(f"Structured sample {sample.sample_id} needs at least two rows.")
        yield {"modality": modality, "inputs": {"values": values}}
        return
    if modality in {"3d_geometry", "spatial_motion", "robotics_actions"}:
        coordinates = inputs["coordinates"][:, : block_size + 1]
        kind_ids = inputs["kind_ids"][:, : block_size + 1]
        if coordinates.size(1) < 2:
            raise MultimodalExperimentError(f"Spatial sample {sample.sample_id} needs at least two steps.")
        yield {"modality": modality, "inputs": {"coordinates": coordinates, "kind_ids": kind_ids}}
        return
    if modality == "graphs_knowledge":
        nodes = inputs["node_features"]
        if nodes.size(1) > block_size:
            raise MultimodalExperimentError(f"Graph sample {sample.sample_id} exceeds block_size nodes.")
        yield {"modality": modality, "inputs": inputs}
        return
    raise MultimodalExperimentError(f"No training task adapter exists for modality {modality!r}.")


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "modality": batch["modality"],
        "inputs": {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch["inputs"].items()
        },
    }


def _evaluate(
    model: AuroraMultimodalSystem,
    batches: Iterable[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    per_modality: dict[str, list[float]] = {}
    with torch.no_grad():
        for batch in batches:
            loss = compute_modality_loss(model, _to_device(batch, device))
            value = float(loss.item())
            losses.append(value)
            per_modality.setdefault(batch["modality"], []).append(value)
    if not losses:
        raise MultimodalExperimentError("Held-out test split produced no evaluation batches.")
    return {
        "mean_loss": sum(losses) / len(losses),
        "batch_count": len(losses),
        "per_modality": {
            name: {"mean_loss": sum(values) / len(values), "batch_count": len(values)}
            for name, values in sorted(per_modality.items())
        },
    }


def run_multimodal_experiment(
    *,
    manifest_path: str | Path,
    staging_root: str | Path,
    intake_report_path: str | Path,
    aaia_report_path: str | Path,
    split_assignments_path: str | Path,
    output_dir: str | Path,
    launch: bool = False,
    epochs: int = 5,
    patience: int = 2,
    block_size: int = 128,
    d_model: int = 128,
    n_heads: int = 4,
    n_layers: int = 4,
    learning_rate: float = 1e-4,
    seed: int = 42,
    device_name: str = "auto",
    registry: ModalityDecoderRegistry | None = None,
    rights_report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Preflight all approved samples; train only when launch=True is explicit."""
    if epochs < 1 or patience < 1 or learning_rate <= 0:
        raise ValueError("epochs, patience and learning_rate must be positive.")
    torch.manual_seed(seed)
    samples, split_report = load_verified_dataset(
        manifest_path=manifest_path,
        staging_root=staging_root,
        intake_report_path=intake_report_path,
        aaia_report_path=aaia_report_path,
        split_assignments_path=split_assignments_path,
    )
    if not samples:
        raise MultimodalExperimentError("No AAIA-approved samples are available.")

    registry = registry or default_decoder_registry()
    split_samples = {
        split: [sample for sample in samples if sample.split == split]
        for split in ("train", "validation", "test")
    }
    modality_counts = {
        split: dict(Counter(sample.modality for sample in subset))
        for split, subset in split_samples.items()
    }
    modalities = set(sample.modality for sample in samples)
    for modality in modalities:
        absent = [split for split, counts in modality_counts.items() if counts.get(modality, 0) == 0]
        if absent:
            raise MultimodalExperimentError(
                f"Modality {modality!r} needs source-isolated samples in train, validation and test; missing {absent}."
            )

    structured_dims: dict[str, int] = {}
    spatial_dims: dict[str, int] = {}
    graph_dim = 1
    # Decode one sample per modality to validate adapters and infer explicit schema widths.
    for modality in sorted(modalities):
        sample = next(item for item in samples if item.modality == modality)
        decoded = registry.decode(sample)
        if modality in {"tables", "scientific_data", "sensor_timeseries", "geospatial"}:
            structured_dims[modality] = int(decoded["values"].size(-1))
        elif modality in {"3d_geometry", "spatial_motion", "robotics_actions"}:
            spatial_dims[modality] = int(decoded["coordinates"].size(-1))
        elif modality == "graphs_knowledge":
            graph_dim = int(decoded["node_features"].size(-1))
    # Verify every sample decodes and shares the configured feature schema before training.
    schema_signatures: dict[str, tuple[int, ...]] = {}
    for sample in samples:
        decoded = registry.decode(sample)
        if sample.modality in {"tables", "scientific_data", "sensor_timeseries", "geospatial"}:
            signature = (int(decoded["values"].size(-1)),)
        elif sample.modality in {"3d_geometry", "spatial_motion", "robotics_actions"}:
            signature = (int(decoded["coordinates"].size(-1)),)
        elif sample.modality == "graphs_knowledge":
            signature = (int(decoded["node_features"].size(-1)),)
        elif sample.modality in {"audio", "speech", "music"} and "waveform" in decoded:
            signature = (int(decoded["waveform"].size(1)),)
        else:
            signature = ()
        previous = schema_signatures.setdefault(sample.modality, signature)
        if previous != signature:
            raise MultimodalExperimentError(
                f"Modality {sample.modality!r} has inconsistent feature schema across samples: "
                f"expected {previous}, received {signature} for sample {sample.sample_id}."
            )
        for _ in _prepare_sample(sample, registry, block_size=block_size, patch_size=16, seed=seed):
            pass

    if not structured_dims:
        structured_dims = {"tables": 1}
    if not spatial_dims:
        spatial_dims = {"spatial_motion": 1}
    config = ModelConfig(
        block_size=block_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        dropout=0.1,
    )
    model = AuroraMultimodalSystem(
        config,
        structured_input_dims=structured_dims,
        spatial_input_dims=spatial_dims,
        graph_node_feature_dim=graph_dim,
        vision_image_size=128,
        vision_patch_size=16,
    )
    device = torch.device(
        "cuda" if device_name == "auto" and torch.cuda.is_available()
        else "cpu" if device_name == "auto"
        else device_name
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise MultimodalExperimentError("CUDA was requested but is not available.")
    model.to(device)

    report: dict[str, Any] = {
        "schema_version": 1,
        "algorithm": "AURORA_MULTIMODAL_EXPERIMENT_V1",
        "status": "preflight_passed_waiting_for_explicit_launch",
        "sample_count": len(samples),
        "modality_counts": modality_counts,
        "split_integrity": split_report,
        "model_config": config.to_dict(),
        "device": str(device),
        "training_started": False,
        "weights_changed": False,
        "training_sampling": _sampling_diagnostics(split_samples["train"]),
        "note": "Preflight validates AAIA receipts, file hashes, split isolation and installed decoders. Use --launch only after reviewing the corpus and experiment settings.",
    }
    if not launch:
        report["rights_gate"] = "not_checked_preflight_only"
        return report

    if rights_report_path is None:
        raise MultimodalExperimentError("A rights-clearance report is required before any model-weight update.")
    try:
        rights_report = verify_training_rights(samples, rights_report_path)
    except TrainingRightsGateError as exc:
        raise MultimodalExperimentError(f"Training rights gate blocked launch: {exc}") from exc
    report["rights_gate"] = rights_report

    epoch_counter = [0]
    def train_factory():
        current_epoch = epoch_counter[0]
        epoch_counter[0] += 1
        ordered = _balanced_sample_order(split_samples["train"], seed + current_epoch)
        def batches():
            for sample in ordered:
                yield from _prepare_sample(
                    sample, registry, block_size=block_size, patch_size=16,
                    seed=seed + current_epoch,
                )
        return (_to_device(batch, device) for batch in batches())

    def validation_factory():
        def batches():
            for sample in split_samples["validation"]:
                yield from _prepare_sample(
                    sample, registry, block_size=block_size, patch_size=16, seed=seed,
                )
        return (_to_device(batch, device) for batch in batches())

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    destination = Path(output_dir)
    checkpoint = destination / "aurora-multimodal-best.pt"
    training_report = fit(
        model,
        optimizer,
        train_factory,
        validation_factory,
        compute_loss=compute_modality_loss,
        epochs=epochs,
        patience=patience,
        checkpoint_path=checkpoint,
    )
    def test_batches():
        for sample in split_samples["test"]:
            yield from _prepare_sample(
                sample, registry, block_size=block_size, patch_size=16, seed=seed,
            )
    test_report = _evaluate(model, test_batches(), device)
    report.update({
        "status": "training_completed",
        "training": training_report,
        "test_evaluation": test_report,
        "checkpoint_path": str(checkpoint),
        "training_started": True,
        "weights_changed": True,
        "note": "A real training run completed. Preserve this report with the AAIA, intake, split and dataset manifest files. Test results are for the held-out split only.",
    })
    return report
