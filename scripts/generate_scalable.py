"""Generate tokenizer-native text from a trained AURORA scalable checkpoint."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from aurora.scalable_model import AuroraScalableTransformer, ScalableModelConfig
from aurora.tokenizer import ByteTokenizer, SentencePieceTokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tokenizer-model", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable.")
    try:
        checkpoint = torch.load(Path(args.checkpoint), map_location=device, weights_only=True)
        if checkpoint.get("format") != "aurora-scalable-text-v1":
            raise ValueError("Unsupported AURORA scalable checkpoint format.")
        config = ScalableModelConfig(**checkpoint["model_config"])
        if config.tokenizer == "sentencepiece-v1":
            if not args.tokenizer_model:
                raise ValueError("--tokenizer-model is required for sentencepiece-v1 checkpoints.")
            tokenizer = SentencePieceTokenizer(args.tokenizer_model)
            digest = hashlib.sha256(Path(args.tokenizer_model).read_bytes()).hexdigest()
            if digest != checkpoint.get("tokenizer_model_sha256"):
                raise ValueError("SentencePiece model SHA-256 does not match the checkpoint.")
            if tokenizer.vocab_size != config.vocab_size:
                raise ValueError("SentencePiece vocabulary size does not match checkpoint config.")
        else:
            if args.tokenizer_model:
                raise ValueError("--tokenizer-model is only valid for sentencepiece-v1 checkpoints.")
            tokenizer = ByteTokenizer()
        model = AuroraScalableTransformer(config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        prompt_ids = tokenizer.encode(args.prompt)
        if not prompt_ids:
            raise ValueError("Prompt encoded to an empty token sequence.")
        input_ids = torch.tensor([prompt_ids[-config.block_size:]], dtype=torch.long, device=device)
        with torch.inference_mode():
            output = model.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
        print(tokenizer.decode(output[0, input_ids.size(1):].tolist()))
    except (OSError, KeyError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
