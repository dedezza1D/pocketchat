"""Measured data for Season 2, Part 2 (finding the paragraph with a search). Run from the pocketchat folder:

    PYTHONUTF8=1 uv run python scripts/posts/s2_2_retrieval.py > evals/posts/s2_2_retrieval.json

Read from evals/qa_sft_read_bm25.json (the reading model, 500 SQuAD validation questions, closed book, open book and
the paragraph BM25 ranks first, scripts/eval_qa.py):
- the scores of the three modes and the retrieval summary, recomputed from the answers and checked against the file;
- exact match by confidence range, recomputed the same way;
- the confidence of answers given a right or a wrong paragraph by the search;
- what a confidence threshold would do if answers below it were replaced by "not sure": how many answers stay, how
  often those are exactly right, how many right and wrong answers it hides, and (with the search) how many of the
  answers given a wrong paragraph it hides;
- the examples quoted in the edition: answers, confidences, the rank of the right paragraph, the start of both
  paragraphs and the words each one shares with the question.
The search is built again over the same paragraphs; the first paragraph and the rank of the right one must match the
file.
"""
import json
import statistics
import sys

from datasets import load_dataset

from pocketchat.retrieval import BM25, words

SQUAD_REVISION = "7b6d24c440a36b6815f21b70d25016731768db1f"  # the revision of scripts/eval_qa.py
RUN = "evals/qa_sft_read_bm25.json"
EXAMPLES = {
    "tesla_death": "56df9e2838dc4217001520f9",
    "abc_president": "5727780a5951b619008f8aa0",
    "normandy": "56ddde6b9a695914005b9628",
}
CONFIDENCE_BINS = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)
THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5)


def pct(x: float) -> float:
    return round(100 * x, 1)


def close(a: float, b: float) -> bool:
    return abs(a - b) < 1e-9


def check(ok: bool, what: str) -> None:
    if not ok:
        sys.exit(f"mismatch with {RUN}: {what}")


run = json.load(open(RUN, encoding="utf-8"))
rows = list(load_dataset("rajpurkar/squad", split="validation", revision=SQUAD_REVISION))
squad = {r["id"]: r for r in rows}
by_mode = {m: [a for a in run["answers"] if a["mode"] == m] for m in ("closed", "open", "retrieved")}
answer = {(a["mode"], a["id"]): a for a in run["answers"]}

scores = {}
for mode, rs in by_mode.items():
    s = {k: sum(r[k] for r in rs) / len(rs) for k in ("exact", "f1", "contains")}
    s["words"] = sum(len(r["answer"].split()) for r in rs) / len(rs)
    for k, v in s.items():
        check(close(v, run["summary"][mode][k]), f"{mode} {k}")
    scores[mode] = {k: (round(v, 1) if k == "words" else pct(v)) for k, v in s.items()} | {"n": len(rs)}

ret = by_mode["retrieved"]
right = [r for r in ret if r["rank"] == 1]
wrong = [r for r in ret if r["rank"] != 1]
retrieval = {
    "paragraphs": run["settings"]["retrieval"]["paragraphs"],
    "top1": pct(sum(r["rank"] == 1 for r in ret) / len(ret)),
    "top3": pct(sum(r["rank"] is not None and r["rank"] <= 3 for r in ret) / len(ret)),
    "top5": pct(sum(r["rank"] is not None and r["rank"] <= 5 for r in ret) / len(ret)),
    "cut": sum(r["cut"] for r in ret),
    "right_paragraph": {"n": len(right), "exact": pct(sum(r["exact"] for r in right) / len(right))},
    "wrong_paragraph": {"n": len(wrong), "exact": pct(sum(r["exact"] for r in wrong) / len(wrong)),
                        "exact_count": int(sum(r["exact"] for r in wrong))},
    "lost_points": round(scores["open"]["exact"] - scores["retrieved"]["exact"], 1),
}
stored = run["summary"]["retrieved"]["retrieval"]
check(retrieval["right_paragraph"]["n"] == stored["right_paragraph"]["n"], "right paragraph count")
same = sum(r["answer"] == answer[("open", r["id"])]["answer"] for r in right)
retrieval["right_paragraph"]["same_answer_as_open_book"] = same


def bins(rs):
    out = []
    for k, (low, high) in enumerate(zip(CONFIDENCE_BINS, CONFIDENCE_BINS[1:])):
        last = k == len(CONFIDENCE_BINS) - 2
        g = [r for r in rs if low <= r["confidence"] < high or (last and r["confidence"] == high)]
        out.append({"from": pct(low), "to": pct(high), "n": len(g),
                    "exact": pct(sum(r["exact"] for r in g) / len(g)) if g else None})
    return out


confidence = {mode: bins(rs) for mode, rs in by_mode.items()}
for mode in by_mode:
    check([g["n"] for g in confidence[mode]] == [g["n"] for g in run["summary"][mode]["by_confidence"]],
          f"{mode} confidence groups")


def spread(rs):
    c = [r["confidence"] for r in rs]
    return {"n": len(c), "median": round(statistics.median(c), 3), "at_least_50": pct(sum(x >= 0.5 for x in c) / len(c))}


confidence_by_paragraph = {"right": spread(right), "wrong": spread(wrong)}


def threshold(rs, low):
    shown = [r for r in rs if r["confidence"] >= low]
    hidden = [r for r in rs if r["confidence"] < low]
    right_total = sum(r["exact"] for r in rs)
    hidden_right = sum(r["exact"] for r in hidden)
    out = {"below": pct(low), "shown": len(shown),
           "shown_exact": pct(sum(r["exact"] for r in shown) / len(shown)) if shown else None,
           "hidden": len(hidden), "hidden_right": int(hidden_right), "hidden_wrong": len(hidden) - int(hidden_right),
           "right_kept": pct((right_total - hidden_right) / right_total)}
    if "rank" in rs[0]:
        out["wrong_paragraph_hidden"] = sum(1 for r in hidden if r["rank"] != 1)
    return out


abstention = {mode: [threshold(by_mode[mode], low) for low in THRESHOLDS] for mode in ("open", "retrieved")}

paragraphs = list(dict.fromkeys(r["context"] for r in rows))
check(len(paragraphs) == retrieval["paragraphs"], "number of paragraphs")
index = BM25(paragraphs)
examples = {}
for name, qid in EXAMPLES.items():
    q = squad[qid]
    r = answer[("retrieved", qid)]
    ranking = index.search(q["question"])
    first = paragraphs[ranking[0]]
    check(first.startswith(r["retrieved"]), f"{name} first paragraph")
    check(ranking.index(paragraphs.index(q["context"])) + 1 == r["rank"], f"{name} rank")
    asked = set(words(q["question"]))
    examples[name] = {
        "question": q["question"], "references": r["references"],
        "open": {"answer": answer[("open", qid)]["answer"], "exact": answer[("open", qid)]["exact"],
                 "confidence": pct(answer[("open", qid)]["confidence"])},
        "retrieved": {"answer": r["answer"], "exact": r["exact"], "confidence": pct(r["confidence"])},
        "closed": {"answer": answer[("closed", qid)]["answer"]},
        "rank_of_right_paragraph": r["rank"],
        "right_paragraph": {"start": q["context"][:300], "shared_words": sorted(asked & set(words(q["context"])))},
        "first_paragraph": {"start": first[:300], "shared_words": sorted(asked & set(words(first)))},
    }

print(json.dumps({"run": RUN, "settings": run["settings"], "scores": scores, "retrieval": retrieval,
                  "confidence": confidence, "confidence_by_paragraph": confidence_by_paragraph, "abstention": abstention,
                  "examples": examples}, ensure_ascii=False, indent=1))
