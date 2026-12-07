"""Non-training preflight for a proposed modern AURORA foundation run.

This command never creates a model, optimizer, checkpoint, or training step.
It verifies the existing rights, corpus, tokenizer, model authorization and
compute prerequisites and exits non-zero when any required gate is missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from aurora.corpus_quality import audit_text_corpus
from aurora.text_pretraining import load_corpus
from aurora.training_rights_gate import verify_training_rights


def preflight(*, config_path, tokenizer_model_path, manifest_path, corpus_root,
              rights_report_path, tokenizer_receipt_path=None, device_name="auto") -> dict:
    checks: list[dict] = []

    def record(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    config_file = Path(config_path)
    tokenizer_file = Path(tokenizer_model_path)
    manifest_file = Path(manifest_path)
    root = Path(corpus_root)
    rights_file = Path(rights_report_path)
    tokenizer_receipt_file = Path(tokenizer_receipt_path) if tokenizer_receipt_path else None

    config = {}
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
        model = config.get("model", {})
        promotion = config.get("promotion", {})
        authorized = promotion.get("training_authorized") is True
        record("model_config", True, f"Loaded candidate config; status={config.get('status')!r}.")
        record("model_training_authorization", authorized,
               "promotion.training_authorized must be explicitly true; current value is "
               f"{promotion.get('training_authorized')!r}.")
    except (OSError, json.JSONDecodeError) as exc:
        record("model_config", False, str(exc))
        model = {}

    required_files = {
        "tokenizer_model": tokenizer_file,
        "training_manifest": manifest_file,
        "corpus_root": root,
        "rights_report": rights_file,
    }
    for name, path in required_files.items():
        exists = path.is_file() if name != "corpus_root" else path.is_dir()
        record(name, exists, str(path) if exists else f"Required path is missing: {path}")

    samples = []
    if manifest_file.is_file() and root.is_dir():
        try:
            samples, _ = load_corpus(manifest_file, root)
            record("manifest_integrity", True, f"Loaded {len(samples)} hash-verified, source-isolated samples.")
        except Exception as exc:
            record("manifest_integrity", False, str(exc))
    else:
        record("manifest_integrity", False, "Manifest and corpus directory are required before this check.")

    if samples and rights_file.is_file():
        try:
            receipt = verify_training_rights(samples, rights_file)
            record("exact_sample_rights", True,
                   f"Matched explicit training-scope rights evidence for {receipt['cleared_sample_count']} samples; issuer authenticity and legal status are not independently certified.")
        except Exception as exc:
            record("exact_sample_rights", False, str(exc))
    else:
        record("exact_sample_rights", False, "Cannot verify rights without the exact manifest samples and rights report.")

    if samples and rights_file.is_file() and tokenizer_file.is_file() and tokenizer_receipt_file and tokenizer_receipt_file.is_file():
        try:
            from aurora.tokenizer_research import verify_tokenizer_training_receipt
            verified = verify_tokenizer_training_receipt(
                samples, manifest_path=manifest_file,
                rights_report_path=rights_file, model_path=tokenizer_file,
                receipt_path=tokenizer_receipt_file,
            )
            record("tokenizer_provenance", True,
                   f"Verified tokenizer receipt for {verified['training_sample_count']} exact train-split samples.")
        except Exception as exc:
            record("tokenizer_provenance", False, str(exc))
    else:
        record("tokenizer_provenance", False,
               "A tokenizer receipt matching the exact train split, manifest, rights report and model file is required.")

    if manifest_file.is_file() and root.is_dir() and isinstance(model, dict):
        try:
            block_size = int(model.get("block_size", 0))
            audit = audit_text_corpus(manifest_file, root, context_bytes=block_size)
            suitable = audit.get("training_suitability") == "candidate_for_further_benchmarking"
            record("corpus_scale_and_integrity", suitable,
                   json.dumps({k: audit.get(k) for k in (
                       "valid_samples", "total_bytes", "unique_source_entities",
                       "documents_longer_than_context", "training_suitability", "warnings"
                   )}, ensure_ascii=False))
        except Exception as exc:
            record("corpus_scale_and_integrity", False, str(exc))
    else:
        record("corpus_scale_and_integrity", False, "Cannot audit without valid corpus paths and model context.")

    if tokenizer_file.is_file():
        try:
            import sentencepiece as spm
            processor = spm.SentencePieceProcessor(model_file=str(tokenizer_file))
            expected = int(model.get("vocab_size", -1))
            actual = int(processor.get_piece_size())
            record("tokenizer_compatibility", actual == expected,
                   f"Tokenizer vocabulary={actual}; model vocabulary={expected}.")
            if samples:
                from aurora.unified_training import encode_samples
                streams = encode_samples(samples, processor)
                block = int(model.get("block_size", 0))
                lengths = {split: max((int(x.numel()) for x in stream.chunks), default=0)
                           for split, stream in streams.items()}
                long_enough = all(length > block for length in lengths.values())
                record("token_context_coverage", long_enough,
                       f"Longest tokenized document by split={lengths}; each must exceed block_size={block}.")
        except Exception as exc:
            record("tokenizer_compatibility", False, str(exc))
    else:
        record("tokenizer_compatibility", False, "A separately versioned SentencePiece .model file is required.")

    if device_name == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_name
    device_ok = device != "cuda" or torch.cuda.is_available()
    record("compute_device", device_ok,
           f"Selected device={device}; CUDA available={torch.cuda.is_available()}.")
    if device == "cpu":
        record("compute_efficiency_warning", False,
               "A 70M-parameter foundation run on CPU is likely impractically slow; use a suitable GPU runner.")
    elif device_ok:
        record("compute_efficiency_warning", True,
               f"GPU device selected: {torch.cuda.get_device_name(0) if device == 'cuda' else device}.")

    blockers = [item for item in checks if not item["passed"]]
    return {
        "schema_version": 1,
        "experiment": "AURORA_MODERN_FOUNDATION_PREFLIGHT",
        "status": "ready_for_manual_launch" if not blockers else "blocked",
        "training_started": False,
        "weights_updated": False,
        "checks_passed": len(checks) - len(blockers),
        "checks_total": len(checks),
        "blockers": blockers,
        "checks": checks,
        "note": "Preflight does not launch training or certify legal rights; it verifies supplied receipts and technical readiness only.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/model-modern-70m-research.json")
    parser.add_argument("--tokenizer-model", required=True)
    parser.add_argument("--tokenizer-receipt", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--corpus-root", required=True)
    parser.add_argument("--rights-report", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--report", default="pretraining-preflight.json")
    args = parser.parse_args()
    report = preflight(
        config_path=args.config, tokenizer_model_path=args.tokenizer_model,
        manifest_path=args.manifest, corpus_root=args.corpus_root,
        rights_report_path=args.rights_report, tokenizer_receipt_path=args.tokenizer_receipt,
        device_name=args.device,
    )
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "ready_for_manual_launch" else 2


if __name__ == "__main__":
    raise SystemExit(main())
