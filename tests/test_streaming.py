import http.client
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import chat  # noqa: E402
import serve  # noqa: E402

from pocketchat.model import GPT, GPTConfig  # noqa: E402
from pocketchat.streaming import TextStream  # noqa: E402
from pocketchat.tokenizer import BPETokenizer  # noqa: E402

SPECIALS = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|end|>"]


def tokenizer():
    return BPETokenizer.train(["What is water made of? Water is made of hydrogen and oxygen. " * 30], vocab_size=300,
                              special_tokens=SPECIALS)


def test_a_character_split_across_tokens_waits_for_its_last_byte():
    tok = tokenizer()
    ids = tok.encode("café")
    stream = TextStream(tok)
    pieces = [stream.push(i) for i in ids]
    assert pieces[-2] == ""
    assert "".join(pieces) + stream.flush() == "café"


@pytest.fixture
def server():
    tok = tokenizer()
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=tok.vocab_size, seq_len=32, n_layer=1, n_head=2, n_embd=32)).eval()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(model, tok, "cpu"))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield model, tok, httpd.server_port
    httpd.shutdown()


def post(port, body):
    conn = http.client.HTTPConnection("127.0.0.1", port)
    conn.request("POST", "/chat", json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    return resp.status, [json.loads(line[6:]) for line in resp.read().split(b"\n") if line.startswith(b"data: ")]


@pytest.mark.parametrize("cache", [False, True])
def test_the_page_gets_the_reply_the_terminal_chat_gives(server, cache):
    model, tok, port = server
    status, evs = post(port, {"turns": [{"role": "user", "text": "What is water made of?"}], "cache": cache,
                              "seed": 7})
    assert status == 200 and evs[-1]["done"]
    text = "".join(e["text"] for e in evs[:-1])
    assert text.strip() == chat.reply(model, tok, [("user", "What is water made of?")], "cpu", 200, 0.7, 0.9, 1.1, 7)


def test_a_conversation_that_does_not_end_with_the_user_is_refused(server):
    _, _, port = server
    assert post(port, {"turns": [{"role": "assistant", "text": "hi"}]})[0] == 400
