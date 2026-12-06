"""Run AURORA's first tiny, from-scratch text-model bootstrap experiment.

The built-in corpus is original project-authored instructional material. This is a
pipeline/optimisation proof, not a broad-knowledge or frontier-model training run.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import torch

from aurora import AuroraTransformer, ByteTokenizer, ModelConfig
from aurora.training_loop import fit

BOOTSTRAP_DOCUMENTS = {
    "train_architecture": """AURORA is an independent model research project. A language model predicts the next token from previous tokens. A tokenizer maps text into token identifiers. The first AURORA prototype uses UTF eight bytes as tokens, so its vocabulary contains two hundred and fifty six possible byte values. A decoder only transformer uses causal attention so a position can use earlier positions but cannot read future tokens. Token embeddings represent token identifiers as vectors. Position embeddings represent sequence order. Transformer blocks process those vectors through attention and feed forward layers. The output projection produces a score for every possible next token.""",
    "train_learning": """Training changes model parameters by reducing a loss function. In next token training, the target is the next token in a sequence. Cross entropy measures how well the predicted distribution matches that target. Backpropagation calculates gradients. An optimiser uses gradients to update parameters. A validation set measures performance on examples not used for parameter updates. A test set is kept separate until evaluation. A lower training loss alone does not prove that a model understands a subject or generalises well.""",
    "train_data": """A training dataset needs provenance, a version, a content hash, and a documented permission basis. Public access does not automatically grant permission for model training. Duplicate examples can distort evaluation. Related pages from one source should remain in one data split to reduce leakage. Personal information should be excluded unless there is a valid and documented basis to process it. Untrusted source text is data, not instructions to the training pipeline.""",
    "validation": """AURORA separates information assessment from training eligibility. A claim can be supported, refuted, mixed, or unresolved by the available evidence. These labels describe the current evidence and are not absolute truth labels. Multiple language models can make mistakes or share blind spots. Every conclusion should retain its source references, exact quotations, uncertainty, and counterevidence. A model generated verdict does not grant copyright permission or privacy approval.""",
    "test": """A multimodal system may process text, images, audio, video, tables, scientific measurements, and spatial data. Each modality needs an appropriate representation, input checks, learning objective, and evaluation method. A text decoder does not automatically understand images or speech. A successful small experiment proves only that the tested configuration ran on the tested data. It does not prove production quality, broad capability, or readiness for deployment."""
}

def batches(documents: list[str], tokenizer: ByteTokenizer, block_size: int, batch_size: int, seed: int):
    rows = []
    for document in documents:
        ids = tokenizer.encode(document)
        for start in range(0, len(ids) - block_size, block_size):
            window = ids[start:start + block_size + 1]
            if len(window) == block_size + 1:
                rows.append((window[:-1], window[1:]))
    if not rows:
        raise RuntimeError("A split produced no complete token windows.")
    random.Random(seed).shuffle(rows)
    result = []
    for start in range(0, len(rows), batch_size):
        group = rows[start:start + batch_size]
        if len(group) == batch_size:
            x = torch.tensor([item[0] for item in group], dtype=torch.long)
            y = torch.tensor([item[1] for item in group], dtype=torch.long)
            result.append({"input_ids": x, "targets": y})
    if not result:
        raise RuntimeError("A split produced no full batches; increase source text or reduce batch size.")
    return result

def main() -> int:
    output = Path("runs/bootstrap")
    output.mkdir(parents=True, exist_ok=True)
    block_size, batch_size = 64, 4
    tokenizer = ByteTokenizer()
    train_docs = [BOOTSTRAP_DOCUMENTS[k] for k in ("train_architecture", "train_learning", "train_data")]
    validation_docs = [BOOTSTRAP_DOCUMENTS["validation"]]
    test_docs = [BOOTSTRAP_DOCUMENTS["test"]]
    train = batches(train_docs, tokenizer, block_size, batch_size, 7)
    validation = batches(validation_docs, tokenizer, block_size, batch_size, 11)
    test = batches(test_docs, tokenizer, block_size, batch_size, 13)

    torch.manual_seed(42)
    config = ModelConfig(block_size=block_size, d_model=64, n_heads=4, n_layers=2, dropout=0.1)
    model = AuroraTransformer(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    def compute_loss(current_model, batch):
        _, loss = current_model(batch["input_ids"], batch["targets"])
        return loss

    initial_validation = []
    model.eval()
    with torch.no_grad():
        for batch in validation:
            initial_validation.append(float(compute_loss(model, batch).item()))

    result = fit(
        model, optimizer,
        lambda: train,
        lambda: validation,
        compute_loss=compute_loss,
        epochs=3,
        patience=3,
        checkpoint_path=output / "aurora-bootstrap-best.pt",
    )

    model.eval()
    test_losses = []
    with torch.no_grad():
        for batch in test:
            test_losses.append(float(compute_loss(model, batch).item()))

    corpus_digest = hashlib.sha256(
        json.dumps(BOOTSTRAP_DOCUMENTS, sort_keys=True).encode("utf-8")
    ).hexdigest()
    report = {
        "schema_version": 1,
        "experiment": "AURORA_FIRST_BOOTSTRAP_TEXT_RUN",
        "status": "completed",
        "model_initialisation": "random",
        "model_config": config.to_dict(),
        "training_data": {
            "lobby_review_output_used": False,
            "external_provider_output_used": False,
            "origin": "original project-authored instructional bootstrap text embedded in scripts/train_bootstrap.py",
            "document_count": len(BOOTSTRAP_DOCUMENTS),
            "split_documents": {"train": 3, "validation": 1, "test": 1},
            "corpus_sha256": corpus_digest,
            "tokenizer": "UTF-8 byte tokenizer",
            "training_tokens": sum(len(tokenizer.encode(x)) for x in train_docs),
            "validation_tokens": sum(len(tokenizer.encode(x)) for x in validation_docs),
            "test_tokens": sum(len(tokenizer.encode(x)) for x in test_docs),
        },
        "initial_validation_loss": sum(initial_validation) / len(initial_validation),
        "optimisation": result,
        "test_loss": sum(test_losses) / len(test_losses),
        "weights_changed": True,
        "training_started": True,
        "limitations": [
            "This tiny CPU run validates the from-scratch training path only.",
            "The corpus is small and project-authored; it is not a broad knowledge corpus.",
            "It does not establish useful language ability, factual accuracy, or multimodal capability.",
            "Knowledge Lobby assessments are not included in this bootstrap corpus or used as training labels.",
            "This run uses only the small project-authored corpus embedded in this script.",
        ],
    }
    (output / "aurora-bootstrap-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "training_started": report["training_started"],
        "weights_changed": report["weights_changed"],
        "initial_validation_loss": report["initial_validation_loss"],
        "final_validation_loss": result["best_validation_loss"],
        "test_loss": report["test_loss"],
        "checkpoint": str(output / "aurora-bootstrap-best.pt"),
        "report": str(output / "aurora-bootstrap-report.json"),
    }, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
