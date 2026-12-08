"""Data for the speed edition of the series (Season 2, Part 4): generation with and without the KV cache.

    uv run python scripts/posts/s2_4_speed.py > evals/posts/s2_4_speed.json

Measured on checkpoints/sft_reinit.pt (the chat model), greedy and with no stop token, so every run writes the same
number of tokens; one warm-up run, then the median of the repeats:
- tokens per second, the time to the first token and the time of each following token, without and with the cache,
  for a short answer, a long answer and a long question;
- the time of every step of the long answer, without and with the cache;
- the memory the cache takes, read from its tensors;
- whether the 30 questions of eval_chat.py get the same answers with and without the cache, greedy and with its
  sampling settings; on the GPU, the uncached sampled answers must also match evals/sft_reinit.json.
"""

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_chat import QUESTIONS  # noqa: E402

from pocketchat.chat_format import END, USER, prompt_ids  # noqa: E402
from pocketchat.checkpoint import load_model  # noqa: E402
from pocketchat.model import KVCache  # noqa: E402

CKPT = "checkpoints/sft_reinit.pt"
SHORT, LONG = 32, 480
SAMPLING = {"temperature": 0.7, "top_k": None, "top_p": 0.9, "repetition_penalty": 1.1}
SEED, MAX_NEW = 1337, 200


def check(ok: bool, what: str) -> None:
    if not ok:
        sys.exit(f"check failed: {what}")


def autocast(device):
    return torch.autocast("cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16, enabled=device == "cuda")


def timed_steps(model, ids, n, use_cache, device) -> list[float]:
    """Seconds from the start of the call to each new token."""
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    x = torch.tensor([ids], device=device)
    times = []
    sync()
    t0 = time.perf_counter()
    with autocast(device):
        for _ in model.stream(x, n, temperature=1.0, top_k=1, use_cache=use_cache):
            sync()
            times.append(time.perf_counter() - t0)
    check(len(times) == n, "every run writes the same number of tokens")
    return times


def runs(model, ids, n, use_cache, device, repeats) -> list[list[float]]:
    timed_steps(model, ids, n, use_cache, device)
    return [timed_steps(model, ids, n, use_cache, device) for _ in range(repeats)]


def gaps(times: list[float]) -> list[float]:
    return [b - a for a, b in zip(times, times[1:])]


def summary(rs: list[list[float]], n: int) -> dict:
    seconds = statistics.median(r[-1] for r in rs)
    return {"tokens": n, "seconds": round(seconds, 4), "tokens_per_second": round(n / seconds, 1),
            "first_token_ms": round(1000 * statistics.median(r[0] for r in rs), 3),
            "next_token_ms": round(1000 * statistics.median(g for r in rs for g in gaps(r)), 3)}


def step_ms(rs: list[list[float]]) -> list[float]:
    """Median time of each step across the repeats; step 0 is the time to the first token."""
    per_run = [[r[0], *gaps(r)] for r in rs]
    return [round(1000 * statistics.median(col), 3) for col in zip(*per_run)]


def answers(model, tok, device, use_cache, sampled) -> list[list[int]]:
    stop = {tok.special_tokens[END], tok.special_tokens[USER]}
    out = []
    for q in QUESTIONS:
        prompt = torch.tensor([prompt_ids(tok, [("user", q)])], device=device)
        kw = dict(SAMPLING, generator=torch.Generator(device=device).manual_seed(SEED)) if sampled else \
            dict(temperature=1.0, top_k=1)
        with autocast(device):
            ids = model.generate(prompt, MAX_NEW, stop_ids=stop, use_cache=use_cache, **kw)
        out.append(ids[0, prompt.shape[1]:].tolist())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = args.device

    model, tok, _ = load_model(CKPT, device)
    seq_len = model.cfg.seq_len
    short_q = prompt_ids(tok, [("user", QUESTIONS[0])])
    long_q = prompt_ids(tok, [("user", " ".join(QUESTIONS))])
    cases = {"short_answer": (short_q, SHORT), "long_answer": (short_q, LONG), "long_question": (long_q, SHORT)}

    speed, steps = {}, {}
    for name, (ids, n) in cases.items():
        check(len(ids) + n <= seq_len, f"{name} fits in the window")
        speed[name] = {"question_tokens": len(ids)}
        for label, use_cache in (("without_cache", False), ("with_cache", True)):
            rs = runs(model, ids, n, use_cache, device, args.repeats)
            speed[name][label] = summary(rs, n)
            if name == "long_answer":
                steps[label] = step_ms(rs)
        speed[name]["speed_up"] = round(speed[name]["with_cache"]["tokens_per_second"]
                                        / speed[name]["without_cache"]["tokens_per_second"], 2)

    cache = KVCache(model.cfg)
    with torch.no_grad(), autocast(device):
        model(torch.tensor([short_q], device=device), cache=cache)
    window = cache.k.nbytes + cache.v.nbytes
    memory = {"dtype": str(cache.k.dtype).removeprefix("torch."), "window_tokens": seq_len,
              "bytes_window": window, "bytes_per_token": window // seq_len}

    same = {}
    for mode, sampled in (("greedy", False), ("sampled", True)):
        plain = answers(model, tok, device, False, sampled)
        cached = answers(model, tok, device, True, sampled)
        differ = [i for i, (a, b) in enumerate(zip(plain, cached)) if a != b]
        same[mode] = {"questions": len(QUESTIONS), "identical": len(QUESTIONS) - len(differ), "differ": differ}
        if sampled and device == "cuda":
            stored = json.loads(Path("evals/sft_reinit.json").read_text())["answers"]
            stop = {tok.special_tokens[END], tok.special_tokens[USER]}
            texts = [tok.decode([t for t in a if t not in stop]) for a in plain]
            check(texts == [r["answer"] for r in stored], "uncached answers match evals/sft_reinit.json")

    conditions = {"device": torch.cuda.get_device_name() if device == "cuda" else platform.processor(),
                  "threads": torch.get_num_threads(), "torch": torch.__version__,
                  "dtype": "bfloat16 autocast" if device == "cuda" else "float32", "repeats": args.repeats}
    settings = {"ckpt": CKPT, "decoding": "greedy, no stop token", "short_answer": SHORT, "long_answer": LONG,
                "same_answers": {"max_new": MAX_NEW, "seed": SEED, "sampling": SAMPLING}}
    print(json.dumps({"conditions": conditions, "settings": settings, "speed": speed, "memory": memory,
                      "same_answers": same, "steps_ms": steps}, indent=1))


if __name__ == "__main__":
    main()
