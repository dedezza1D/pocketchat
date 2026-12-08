"""Data for the speed edition of the series (Season 2, Part 4): how soon the first word reaches the chat page.

    uv run python scripts/posts/s2_4_streaming.py --device cpu --threads 2 > evals/posts/s2_4_streaming.json

Runs scripts/serve.py in a thread with checkpoints/sft_reinit.pt and asks it the 30 questions of eval_chat.py, drawn
with seed 1337, without and with the KV cache, after one warm-up question. For every reply it records, from the client
side over HTTP on this machine, the time until the first piece of text arrives and until the reply ends, next to the
times the server measured and the number of tokens. This is what reaches the page over the network, not what the
browser draws.
"""

import argparse
import http.client
import json
import platform
import statistics
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve  # noqa: E402
from eval_chat import QUESTIONS  # noqa: E402

from pocketchat.checkpoint import load_model  # noqa: E402

CKPT = "checkpoints/sft_reinit.pt"
SEED = 1337


def ask(port, question, use_cache) -> dict:
    conn = http.client.HTTPConnection("127.0.0.1", port)
    body = json.dumps({"turns": [{"role": "user", "text": question}], "cache": use_cache, "seed": SEED})
    t0 = time.perf_counter()
    conn.request("POST", "/chat", body, {"Content-Type": "application/json"})
    first = done = None
    for line in conn.getresponse():
        if not line.startswith(b"data: "):
            continue
        ev = json.loads(line[6:])
        now = 1000 * (time.perf_counter() - t0)
        if "text" in ev and first is None:
            first = now
        if ev.get("done"):
            done = {"tokens": ev["tokens"], "server_first_ms": ev["first_ms"], "server_total_ms": ev["total_ms"],
                    "client_first_ms": round(first, 1) if first is not None else None,
                    "client_total_ms": round(now, 1)}
    conn.close()
    if done is None:
        sys.exit(f"check failed: no final event for {question!r}")
    return done


def median(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return round(statistics.median(values), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    model, tok, _ = load_model(CKPT, args.device)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(model, tok, args.device))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_port

    ask(port, QUESTIONS[0], True)
    results = {}
    for label, use_cache in (("without_cache", False), ("with_cache", True)):
        rows = [dict(question=q, **ask(port, q, use_cache)) for q in QUESTIONS]
        results[label] = {
            "median": {k: median(rows, k) for k in ("tokens", "client_first_ms", "client_total_ms",
                                                    "server_first_ms", "server_total_ms")},
            "empty_replies": sum(r["client_first_ms"] is None for r in rows),
            "replies": rows,
        }
    httpd.shutdown()

    conditions = {"device": torch.cuda.get_device_name() if args.device == "cuda" else platform.processor(),
                  "threads": torch.get_num_threads(), "torch": torch.__version__,
                  "dtype": "bfloat16 autocast" if args.device == "cuda" else "float32"}
    settings = {"ckpt": CKPT, "seed": SEED, "questions": len(QUESTIONS),
                "sampling": "as in chat.py and eval_chat.py: temperature 0.7, top-p 0.9, repetition penalty 1.1, "
                            "up to 200 new tokens"}
    print(json.dumps({"conditions": conditions, "settings": settings, **results}, indent=1))


if __name__ == "__main__":
    main()
