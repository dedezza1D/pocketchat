"""A web page to chat with a fine-tuned checkpoint, with the reply shown as it is written.

    uv run python scripts/serve.py
    then open http://127.0.0.1:8000

Python's standard library only. The page sends the whole conversation; the server answers with server-sent events, one
per piece of text with the milliseconds since the request arrived, and a last one with the totals. Replies are drawn
as in chat.py, and the KV cache can be switched on the page. One reply is generated at a time.
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from chat import fit_history
from pocketchat.chat_format import END, USER, prompt_ids
from pocketchat.checkpoint import load_model
from pocketchat.streaming import TextStream

PAGE = Path(__file__).with_name("chat_page.html")


def events(model, tok, device, turns, use_cache, seed=None, max_new=200, temperature=0.7, top_p=0.9,
           repetition_penalty=1.1):
    """A dict per piece of the reply ({"text", "ms"}), then the totals ({"done", "tokens", "first_ms", "total_ms"})."""
    t0 = time.perf_counter()
    stop = {tok.special_tokens[END], tok.special_tokens[USER]}
    turns = fit_history(tok, turns, model.cfg.seq_len, max_new)
    prompt = torch.tensor([prompt_ids(tok, turns)], device=device)
    g = None if seed is None else torch.Generator(device=device).manual_seed(seed)
    text, tokens, first = TextStream(tok), 0, None
    with torch.autocast("cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16, enabled=device == "cuda"):
        for next_id in model.stream(prompt, max_new, temperature, None, stop, top_p, repetition_penalty, g, use_cache):
            token = next_id.item()
            if token in stop:
                break
            tokens += 1
            piece = text.push(token)
            if piece:
                ms = round(1000 * (time.perf_counter() - t0), 1)
                first = first if first is not None else ms
                yield {"text": piece, "ms": ms}
    tail = text.flush()
    if tail:
        yield {"text": tail, "ms": round(1000 * (time.perf_counter() - t0), 1)}
    yield {"done": True, "tokens": tokens, "first_ms": first, "total_ms": round(1000 * (time.perf_counter() - t0), 1)}


def valid(turns) -> bool:
    return (isinstance(turns, list) and bool(turns)
            and all(isinstance(t, dict) and t.get("role") in ("user", "assistant") and isinstance(t.get("text"), str)
                    for t in turns)
            and turns[-1]["role"] == "user")


def make_handler(model, tok, device):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                return self.send_error(404)
            body = PAGE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/chat":
                return self.send_error(404)
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except ValueError:
                return self.send_error(400)
            if not isinstance(req, dict) or not valid(req.get("turns")):
                return self.send_error(400)
            turns = [(t["role"], t["text"]) for t in req["turns"]]
            seed = req.get("seed") if isinstance(req.get("seed"), int) else None
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            with lock:
                for ev in events(model, tok, device, turns, bool(req.get("cache")), seed):
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()

        def log_message(self, *args):
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/sft_reinit.pt")
    ap.add_argument("--tokenizer", default=None, help="default: the tokenizer recorded in the checkpoint")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    model, tok, _ = load_model(args.ckpt, args.device, args.tokenizer)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(model, tok, args.device))
    print(f"pocketchat on http://{args.host}:{server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
