"""Measured data for Season 2, Part 1 (the model that learns to read). Run from the pocketchat folder:

    PYTHONUTF8=1 uv run python scripts/posts/s2_1_reading.py > evals/posts/s2_1_reading.json

Read from the SQuAD results in evals/ (500 validation questions, greedy decoding, scripts/eval_qa.py):
- the scores of the three checkpoints, closed and open book, recomputed from the answers;
- exact match of the reading model by the first question word;
- how many open-book answers are copied word for word from the paragraph, overall and among answers with F1 0;
- the scores on the paragraphs that are near copies of pretraining text (evals/qa_overlap.json, at least 50% of runs);
- the examples quoted in the edition, with their paragraphs.
For the video, the Tesla question is answered again as eval_qa.py does, to get the answer token by token; every
answer must match the one stored in evals/.
"""
import json
import re
import sys
from collections import defaultdict

import torch
from datasets import load_dataset

from pocketchat.chat_format import END, USER
from pocketchat.checkpoint import load_model
from pocketchat.qa import encode, normalize

SQUAD_REVISION = "7b6d24c440a36b6815f21b70d25016731768db1f"  # the revision of scripts/eval_qa.py
RUNS = {"pretrain": "qa_pretrain", "chat": "qa_sft_reinit", "read": "qa_sft_read"}
CKPTS = {"chat": "checkpoints/sft_reinit.pt", "read": "checkpoints/sft_read.pt"}
EXAMPLES = {
    "tesla_1926": "56e1239acd28a01900c67642",
    "seahawks": "56bf34293aeaaa14008c9559",
    "goodell": "56beafca3aeaaa14008c9207",
    "tesla_death": "56df9e2838dc4217001520f9",
    "matlin": "56d7253b0d65d214001983d5",
    "luther_saints": "56f8ce779b226e1400dd103d",
    "nobel": "56e10aa5cd28a01900c674b5",
}
VIDEO_ID = EXAMPLES["tesla_death"]
VIDEO_ROWS = [("chat", "open"), ("read", "closed"), ("read", "open")]
OVERLAP_MIN = 0.5


def kind(question: str) -> str:
    q = question.lower()
    if re.search(r"\bhow (many|much)\b", q):
        return "How many / How much"
    if re.search(r"\b(what|which) year\b|\bwhen\b", q):
        return "When / What year"
    if re.search(r"\bwho\b|\bwhom\b", q):
        return "Who"
    if re.search(r"\bwhere\b", q):
        return "Where"
    if re.search(r"\bwhy\b", q):
        return "Why"
    if re.search(r"\bhow\b", q):
        return "How"
    return "What / Which / other"


def copied(answer: str, context: str) -> bool:
    a = normalize(answer)
    return bool(a) and f" {a} " in f" {normalize(context)} "


def pct(x: float) -> float:
    return round(100 * x, 1)


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


runs = {name: json.load(open(f"evals/{f}.json", encoding="utf-8")) for name, f in RUNS.items()}
answers = {name: {(a["mode"], a["id"]): a for a in run["answers"]} for name, run in runs.items()}
squad = {r["id"]: r for r in load_dataset("rajpurkar/squad", split="validation", revision=SQUAD_REVISION)}

# the stored summaries must be the mean of the stored answers
scores = {}
for name, run in runs.items():
    scores[name] = {}
    for mode in ("closed", "open"):
        rows = [a for a in run["answers"] if a["mode"] == mode]
        got = {k: mean(rows, k) for k in ("exact", "f1", "contains")}
        for k, v in got.items():
            if abs(v - run["summary"][mode][k]) > 1e-9:
                sys.exit(f"{name} {mode} {k}: summary {run['summary'][mode][k]} != answers {v}")
        scores[name][mode] = {**{k: pct(v) for k, v in got.items()}, "words": round(run["summary"][mode]["words"], 1)}

read_open = [a for a in runs["read"]["answers"] if a["mode"] == "open"]

groups = defaultdict(list)
for a in read_open:
    groups[kind(a["question"])].append(a)
by_type = sorted(({"kind": k, "n": len(v), "exact": pct(mean(v, "exact")), "f1": pct(mean(v, "f1"))}
                  for k, v in groups.items()), key=lambda g: -g["exact"])

zero = [a for a in read_open if a["f1"] == 0]
copies = {"n": len(read_open), "copied": sum(copied(a["answer"], squad[a["id"]]["context"]) for a in read_open),
          "f1_zero": len(zero), "f1_zero_copied": sum(copied(a["answer"], squad[a["id"]]["context"]) for a in zero)}

overlap_ids = {i for i, v in json.load(open("evals/qa_overlap.json", encoding="utf-8")).items()
               if v["pretraining"] >= OVERLAP_MIN}
overlap = {"n": len(overlap_ids), "min_share_of_runs": OVERLAP_MIN}
for name in ("chat", "read"):
    rows = [a for a in runs[name]["answers"] if a["mode"] == "open"]
    seen = [a for a in rows if a["id"] in overlap_ids]
    rest = [a for a in rows if a["id"] not in overlap_ids]
    overlap[name] = {"seen_exact": pct(mean(seen, "exact")), "seen_contains": pct(mean(seen, "contains")),
                     "rest_exact": pct(mean(rest, "exact")), "rest_contains": pct(mean(rest, "contains")),
                     "seen_exact_count": int(sum(a["exact"] for a in seen))}

examples = {}
for key, i in EXAMPLES.items():
    r = squad[i]
    examples[key] = {"id": i, "title": r["title"], "context": r["context"], "question": r["question"],
                     "references": sorted(set(r["answers"]["text"])),
                     "answers": {name: {mode: {k: answers[name][(mode, i)][k] for k in ("answer", "exact", "f1")}
                                        for mode in ("closed", "open")} for name in RUNS}}

# video: the Tesla question again, token by token, exactly as eval_qa.py answers it
device = "cuda" if torch.cuda.is_available() else "cpu"
r = squad[VIDEO_ID]
rows = []
for name, mode in VIDEO_ROWS:
    model, tok, _ = load_model(CKPTS[name], device)
    ids = encode(tok, r["question"], r["context"] if mode == "open" else None, "chat")
    stop = {tok.special_tokens[END], tok.special_tokens[USER]}
    x = torch.tensor([ids], device=device)
    with torch.no_grad(), torch.autocast("cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16,
                                         enabled=device == "cuda"):
        out = model.generate(x, runs[name]["settings"]["max_new"], temperature=1.0, top_k=1, stop_ids=stop)
    new = out[0, len(ids):].tolist()
    body = [t for t in new if t not in tok.special_tokens.values()]
    text = tok.decode(body).strip()
    stored = answers[name][(mode, VIDEO_ID)]
    if text != stored["answer"]:
        sys.exit(f"{name} {mode}: answered {text!r} on {device}, evals/ has {stored['answer']!r}")
    rows.append({"model": name, "mode": mode, "pieces": [tok.decode([t]) for t in body],
                 "ended": bool(new) and new[-1] == tok.special_tokens[END], "exact": stored["exact"]})

start = r["context"].find(answers["read"][("open", VIDEO_ID)]["answer"])
video = {"question": r["question"].strip(), "context": r["context"], "highlight": [start, start + 4] if start >= 0 else None,
         "device": device, "rows": rows,
         "exact": {"chat_open": scores["chat"]["open"]["exact"], "read_open": scores["read"]["open"]["exact"],
                   "read_closed": scores["read"]["closed"]["exact"]}}

print(json.dumps({"settings": runs["read"]["settings"], "scores": scores, "by_type": by_type, "copies": copies,
                  "overlap": overlap, "examples": examples, "video": video}, ensure_ascii=False, indent=1))
