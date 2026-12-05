"""Train the AURORA baseline on a permitted plain-text corpus."""

import argparse
import random
from pathlib import Path

import torch

from aurora import AuroraTransformer, ByteTokenizer, ModelConfig


def get_batch(tokens: torch.Tensor, batch_size: int, block_size: int, device: torch.device):
    max_start = tokens.numel() - block_size - 1
    if max_start < 1:
        raise ValueError("Training corpus is too short for the selected block_size.")
    starts = torch.randint(0, max_start + 1, (batch_size,))
    x = torch.stack([tokens[start : start + block_size] for start in starts])
    y = torch.stack([tokens[start + 1 : start + block_size + 1] for start in starts])
    return x.to(device), y.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to a UTF-8 plain-text training corpus")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", default="checkpoints/aurora-0.1.pt")
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    text = Path(args.data).read_text(encoding="utf-8")
    token_ids = ByteTokenizer().encode(text)
    if len(token_ids) < args.block_size + 2:
        parser.error(f"Corpus must contain at least {args.block_size + 2} UTF-8 bytes")

    tokens = torch.tensor(token_ids, dtype=torch.long)
    config = ModelConfig(
        block_size=args.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    )
    model = AuroraTransformer(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    model.train()
    for step in range(1, args.steps + 1):
        x, y = get_batch(tokens, args.batch_size, config.block_size, device)
        _, loss = model(x, y)
        assert loss is not None
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(f"step {step:>6}/{args.steps} | train loss {loss.item():.4f}")

    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": config.to_dict(),
            "model_state_dict": model.cpu().state_dict(),
            "seed": args.seed,
            "steps": args.steps,
            "training_data_bytes": len(token_ids),
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
