"""Tokenizer comparison utilities for AURORA foundation-model research."""
from __future__ import annotations
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable, Any
from aurora.tokenizer import ByteTokenizer

def _validate_texts(texts: Iterable[str]) -> list[str]:
    values = list(texts)
    if not values:
        raise ValueError("At least one non-empty text sample is required.")
    if any(not isinstance(value, str) for value in values):
        raise TypeError("Tokenizer benchmark samples must be strings.")
    if not any(value for value in values):
        raise ValueError("Tokenizer benchmark samples cannot all be empty.")
    return values

def _metrics(name: str, encoded: list[list[int]], texts: list[str], decoded: list[str]) -> dict[str, Any]:
    byte_count = sum(len(text.encode("utf-8")) for text in texts)
    character_count = sum(len(text) for text in texts)
    token_count = sum(len(row) for row in encoded)
    sample_count = len(texts)
    exact = sum(a == b for a, b in zip(texts, decoded))
    return {
        "schema_version": 1, "tokenizer": name, "sample_count": sample_count,
        "utf8_bytes": byte_count, "unicode_characters": character_count,
        "token_count": token_count,
        "bytes_per_token": byte_count / token_count if token_count else None,
        "tokens_per_1000_characters": 1000.0 * token_count / character_count if character_count else None,
        "exact_round_trip_samples": exact, "exact_round_trip_rate": exact / sample_count,
        "all_samples_round_trip_exactly": exact == sample_count,
    }

def benchmark_byte_tokenizer(texts: Iterable[str]) -> dict[str, Any]:
    values = _validate_texts(texts)
    tokenizer = ByteTokenizer()
    encoded = [tokenizer.encode(text) for text in values]
    decoded = [tokenizer.decode(ids) for ids in encoded]
    result = _metrics("byte-v1", encoded, values, decoded)
    result["vocab_size"] = tokenizer.vocab_size
    return result

def _train_sentencepiece_files(
    input_files: Iterable[str | Path], model_prefix: str | Path, *,
    vocab_size: int = 32000, model_type: str = "unigram"
) -> dict[str, str]:
    """Low-level trainer; called only after exact-sample rights verification."""
    files = [str(Path(path)) for path in input_files]
    if vocab_size < 300:
        raise ValueError("vocab_size must be at least 300 when byte_fallback is enabled.")
    if model_type not in {"unigram", "bpe", "char", "word"}:
        raise ValueError("model_type must be unigram, bpe, char or word.")
    if not files:
        raise ValueError("At least one corpus file is required.")
    missing = [path for path in files if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Tokenizer input file not found: {missing[0]}")
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("Install the optional dependency with: pip install -e '.[tokenization]'") from exc
    prefix = str(Path(model_prefix))
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=",".join(files), model_prefix=prefix, vocab_size=vocab_size,
        model_type=model_type, character_coverage=1.0, byte_fallback=True,
        hard_vocab_limit=False, normalization_rule_name="identity",
        add_dummy_prefix=False, remove_extra_whitespaces=False, split_digits=True,
    )
    return {"model": prefix + ".model", "vocabulary": prefix + ".vocab",
            "model_type": model_type, "requested_vocab_size": str(vocab_size)}


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_json(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def train_sentencepiece(
    manifest_path: str | Path, corpus_root: str | Path,
    rights_report_path: str | Path, model_prefix: str | Path, *,
    vocab_size: int = 32000, model_type: str = "unigram",
    receipt_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train on the approved train split and emit a hash-bound tokenizer receipt."""
    if vocab_size < 300:
        raise ValueError("vocab_size must be at least 300 when byte_fallback is enabled.")
    if model_type not in {"unigram", "bpe", "char", "word"}:
        raise ValueError("model_type must be unigram, bpe, char or word.")
    from aurora.text_pretraining import load_corpus
    from aurora.training_rights_gate import verify_training_rights

    samples, _ = load_corpus(manifest_path, corpus_root)
    training_samples = [sample for sample in samples if sample.split == "train"]
    if not training_samples:
        raise ValueError("The corpus manifest contains no training-split samples.")
    rights_receipt = verify_training_rights(training_samples, rights_report_path)
    artifact = _train_sentencepiece_files(
        [sample.path for sample in training_samples], model_prefix,
        vocab_size=vocab_size, model_type=model_type,
    )
    model_file = Path(artifact["model"])
    vocabulary_file = Path(artifact["vocabulary"])
    if not model_file.is_file() or not vocabulary_file.is_file():
        raise RuntimeError("SentencePiece did not produce both model and vocabulary artifacts.")
    manifest_file = Path(manifest_path)
    rights_file = Path(rights_report_path)
    receipt_file = Path(receipt_path) if receipt_path is not None else Path(str(model_file) + ".receipt.json")
    receipt = {
        "schema_version": 1,
        "purpose": "aurora_tokenizer_training_provenance",
        "tokenizer": "sentencepiece",
        "model_type": model_type,
        "requested_vocab_size": vocab_size,
        "model_path": str(model_file),
        "model_sha256": _sha256_file(model_file),
        "vocabulary_path": str(vocabulary_file),
        "vocabulary_sha256": _sha256_file(vocabulary_file),
        "manifest_sha256": _sha256_file(manifest_file),
        "rights_report_sha256": _sha256_file(rights_file),
        "training_sample_count": len(training_samples),
        "training_samples": [
            {"sample_id": sample.sample_id, "source_id": sample.source_id,
             "content_sha256": sample.content_sha256, "split": sample.split}
            for sample in training_samples
        ],
        "training_split_only": True,
        "rights_receipt_status": rights_receipt["status"],
        "legal_clearance_certified": False,
        "issuer_authenticity_verified": False,
        "tokenizer_migration_authorized": False,
        "note": "Hash-bound provenance record for tokenizer construction; it does not independently certify the supplied rights evidence or authorize model training.",
    }
    _atomic_write_json(receipt, receipt_file)
    return {
        **artifact,
        "training_sample_count": len(training_samples),
        "rights_receipt_status": rights_receipt["status"],
        "receipt_path": str(receipt_file),
        "receipt_sha256": _sha256_file(receipt_file),
        "legal_clearance_certified": False,
        "issuer_authenticity_verified": False,
        "training_split_only": True,
    }

def benchmark_sentencepiece(model_path: str | Path, texts: Iterable[str]) -> dict[str, Any]:
    values = _validate_texts(texts)
    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise RuntimeError("Install the optional dependency with: pip install -e '.[tokenization]'") from exc
    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    encoded = [processor.encode(text, out_type=int) for text in values]
    decoded = [processor.decode(ids) for ids in encoded]
    result = _metrics("sentencepiece", encoded, values, decoded)
    result["vocab_size"] = processor.get_piece_size()
    result["model_path"] = str(model_path)
    return result

def benchmark_byte_tokenizer_by_language(samples: dict[str, Iterable[str]]) -> dict[str, Any]:
    """Report byte-v1 metrics independently for each explicitly tagged language."""
    if not isinstance(samples, dict) or not samples:
        raise ValueError("At least one language-tagged sample group is required.")
    results: dict[str, Any] = {}
    for language, texts in sorted(samples.items()):
        if not isinstance(language, str) or not language.strip():
            raise ValueError("Language tags must be non-empty strings.")
        results[language] = benchmark_byte_tokenizer(texts)
    return results


def benchmark_sentencepiece_by_language(
    model_path: str | Path, samples: dict[str, Iterable[str]]
) -> dict[str, Any]:
    """Report SentencePiece metrics independently for each explicit language tag."""
    if not isinstance(samples, dict) or not samples:
        raise ValueError("At least one language-tagged sample group is required.")
    results: dict[str, Any] = {}
    for language, texts in sorted(samples.items()):
        if not isinstance(language, str) or not language.strip():
            raise ValueError("Language tags must be non-empty strings.")
        results[language] = benchmark_sentencepiece(model_path, texts)
    return results


def verify_tokenizer_training_receipt(
    samples: Iterable[Any], *, manifest_path: str | Path,
    rights_report_path: str | Path, model_path: str | Path,
    receipt_path: str | Path,
) -> dict[str, Any]:
    """Verify tokenizer provenance against exact train-split samples and files."""
    try:
        receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read tokenizer training receipt: {exc}") from exc
    if not isinstance(receipt, dict) or receipt.get("schema_version") != 1:
        raise ValueError("Unsupported tokenizer receipt schema.")
    if receipt.get("purpose") != "aurora_tokenizer_training_provenance":
        raise ValueError("Tokenizer receipt purpose is invalid.")
    if receipt.get("training_split_only") is not True:
        raise ValueError("Tokenizer receipt must declare training_split_only=true.")
    if receipt.get("tokenizer_migration_authorized") is not False:
        raise ValueError("Tokenizer receipt must not self-authorize tokenizer migration.")

    train_samples = [sample for sample in samples if getattr(sample, "split", None) == "train"]
    expected_samples = [
        {"sample_id": sample.sample_id, "source_id": sample.source_id,
         "content_sha256": sample.content_sha256, "split": "train"}
        for sample in train_samples
    ]
    if not train_samples or receipt.get("training_samples") != expected_samples:
        raise ValueError("Tokenizer receipt training samples do not exactly match this manifest's train split.")

    expected_hashes = {
        "manifest_sha256": _sha256_file(manifest_path),
        "rights_report_sha256": _sha256_file(rights_report_path),
        "model_sha256": _sha256_file(model_path),
    }
    for key, digest in expected_hashes.items():
        if receipt.get(key) != digest:
            raise ValueError(f"Tokenizer receipt {key} does not match the current file.")
    if Path(receipt.get("model_path", "")).resolve() != Path(model_path).resolve():
        raise ValueError("Tokenizer receipt model path does not match the selected tokenizer.")
    vocabulary_path = Path(receipt.get("vocabulary_path", ""))
    if not vocabulary_path.is_file() or _sha256_file(vocabulary_path) != receipt.get("vocabulary_sha256"):
        raise ValueError("Tokenizer vocabulary artifact is missing or its hash does not match the receipt.")
    return {
        "status": "tokenizer_provenance_verified",
        "training_sample_count": len(train_samples),
        "receipt_sha256": _sha256_file(receipt_path),
        "model_sha256": expected_hashes["model_sha256"],
        "manifest_sha256": expected_hashes["manifest_sha256"],
        "rights_report_sha256": expected_hashes["rights_report_sha256"],
    }
