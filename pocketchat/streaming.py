"""Text of a reply as it is generated, piece by piece."""

from pocketchat.tokenizer import BPETokenizer


class TextStream:
    """Turns token ids into text as they arrive, holding back bytes that don't form a whole character yet."""

    def __init__(self, tok: BPETokenizer):
        self.tok = tok
        self.ids: list[int] = []
        self.sent = 0

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        new, self.sent = text[self.sent :], len(text)
        return new

    def flush(self) -> str:
        text = self.tok.decode(self.ids)
        new, self.sent = text[self.sent :], len(text)
        return new
