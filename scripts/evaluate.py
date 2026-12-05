"""Evaluate a saved AURORA checkpoint on a separate UTF-8 text corpus."""

import argparse
import hashlib
import math
from pathlib import Path

import torch

from aurora import AuroraTransformer, ByteTokenizer, ModelConfig
from aurora.evaluation import evaluate_next_token_loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="Held-out evaluation corpus")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        Path(args.checkpoint), map_location=device, weights_only=True
    )
    config = ModelConfig.from_dict(checkpoint["model_config"])
    raw = Path(args.data).read_bytes()
    evaluation_hash = hashlib.sha256(raw).hexdigest()
    training_hash = checkpoint.get("training_data_sha256")
    if training_hash and evaluation_hash == training_hash:
        parser.error(
            "Evaluation corpus exactly matches the checkpoint's training corpus. "
            "Provide an independent held-out corpus."
        )

    tokens = torch.tensor(
        ByteTokenizer().encode(raw.decode("utf-8")),
        dtype=torch.long,
    )
    model = AuroraTransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    try:
        loss, evaluated_tokens = evaluate_next_token_loss(
            model, tokens, config.block_size, device, args.batch_size
        )
    except ValueError as exc:
        parser.error(str(exc))

    try:
        perplexity = math.exp(loss)
    except OverflowError:
        perplexity = float("inf")

    print(f"Evaluation corpus SHA-256: {evaluation_hash}")
    print(f"Next-byte targets evaluated: {evaluated_tokens}")
    print(f"Evaluation loss (nats/byte): {loss:.6f}")
    print(f"Byte-level perplexity: {perplexity:.6f}")
    print(
        "Interpret this score only against comparable byte-tokenized models "
        "on the same evaluation corpus."
    )
    if not training_hash:
        print("Warning: checkpoint has no training-data hash; overlap could not be checked.")
    else:
        print("Exact-file training/evaluation hash check: passed.")
    print("A low language-model loss is not, by itself, proof of reasoning or general intelligence.")


if __name__ == "__main__":
    main()
