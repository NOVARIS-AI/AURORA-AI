"""A transparent byte-level tokenizer for the first prototype.

Each UTF-8 byte maps directly to one token ID in [0, 255]. This keeps the
baseline simple and avoids downloading a pretrained tokenizer.
"""


class ByteTokenizer:
    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        values = bytes(int(token_id) for token_id in token_ids)
        return values.decode("utf-8", errors="replace")
