"""Evaluate a saved AURORA checkpoint on a separate UTF-8 text corpus."""

import argparse
import math
from pathlib import Path

import torch

from aurora import AuroraTransformer, ByteTokenizer, ModelConfig
from aurora.data import split_tokens
from scripts.train import estimate_loss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="Held-out evaluation corpus")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batches", type=int, default=50)
    args = parser.parse_args()

    if args.batch_size < 1 or args.batches < 1:
        parser.error("--batch-size and --batches must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(Path(args.checkpoint), map_location=device, weights_only=True)
    config = ModelConfig.from_dict(checkpoint["model_config"])
    tokens = torch.tensor(
        ByteTokenizer().encode(Path(args.data).read_text(encoding="utf-8")),
        dtype=torch.long,
    )
    _, evaluation_tokens = split_tokens(tokens, validation_fraction=0.5, block_size=config.block_size)

    model = AuroraTransformer(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    metrics = estimate_loss(
        model, evaluation_tokens, evaluation_tokens, args.batch_size,
        config.block_size, device, args.batches
    )
    loss = metrics["validation"]
    perplexity = math.exp(min(loss, 20.0))
    print(f"Evaluation loss: {loss:.4f}")
    print(f"Approximate byte-level perplexity: {perplexity:.4f}")
    print("Interpret this score only against comparable byte-tokenized models and datasets.")


if __name__ == "__main__":
    main()
