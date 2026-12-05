"""Interactive local chat loop for a trained AURORA checkpoint.

This interface uses AURORA's own weights. It does not call external AI
providers. A chat interface does not make an untrained model intelligent.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from aurora import AuroraTransformer, ByteTokenizer, ModelConfig

def format_chat_prompt(history: list[tuple[str, str]], user_message: str) -> str:
    if not user_message.strip():
        raise ValueError("Message must not be empty.")
    pieces = ["AURORA conversation\n"]
    for user, assistant in history:
        pieces.extend(["User: ", user.strip(), "\nAURORA: ", assistant.strip(), "\n"])
    pieces.extend(["User: ", user_message.strip(), "\nAURORA: "])
    return "".join(pieces)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--history-turns", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.history_turns < 0:
        parser.error("max-new-tokens must be positive and history-turns non-negative")
    if args.temperature <= 0 or args.top_k < 1:
        parser.error("temperature and top-k must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    try:
        checkpoint = torch.load(Path(args.checkpoint), map_location=device, weights_only=True)
        config = ModelConfig.from_dict(checkpoint["model_config"])
        model = AuroraTransformer(config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
    except (OSError, KeyError, RuntimeError, ValueError) as exc:
        parser.error(f"Could not load AURORA checkpoint: {exc}")
    tokenizer = ByteTokenizer()
    history: list[tuple[str, str]] = []
    print("AURORA local chat | external provider APIs: OFF")
    print("Type /exit to quit. Reply quality depends on what this checkpoint learned.")
    print(f"Checkpoint: {args.checkpoint} | steps: {checkpoint.get('fine_tuning_steps', checkpoint.get('steps', 'unknown'))} | device: {device}")
    while True:
        try:
            message = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAURORA chat closed.")
            break
        if message.lower() in {"/exit", "/quit"}:
            print("AURORA chat closed.")
            break
        if not message:
            continue
        prompt = format_chat_prompt(history, message)
        token_ids = tokenizer.encode(prompt)[-model.config.block_size:]
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            output = model.generate(input_ids, max_new_tokens=args.max_new_tokens,
                                    temperature=args.temperature, top_k=args.top_k)
        reply = tokenizer.decode(output[0, len(token_ids):].tolist()).strip()
        reply = reply.split("\nUser:", 1)[0].strip()
        if not reply:
            reply = "(AURORA generated no visible text on this turn.)"
        print(f"\nAURORA: {reply}")
        history.append((message, reply))
        history = history[-args.history_turns:] if args.history_turns else []

if __name__ == "__main__":
    main()
