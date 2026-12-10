"""Search for the paragraph in five ways and measure both the search and the answers it leads to.

    uv run --extra search python scripts/eval_retrieval.py

Same 500 questions, 2,067 paragraphs and reading model as evals/qa_sft_read_bm25.json (scripts/eval_qa.py), so each
strategy is compared with BM25 question by question:
- bm25: shared words, no model (pocketchat/retrieval.py);
- dense: cosine between vectors from a small open embedding model (BAAI/bge-small-en-v1.5, MIT);
- hybrid: the BM25 and dense rankings merged by Reciprocal Rank Fusion;
- bm25+rerank, hybrid+rerank: the first --rerank-top passages put in order by a cross-encoder that reads question and
  passage together (cross-encoder/ms-marco-MiniLM-L6-v2, Apache-2.0, trained on MS MARCO).

Search runs on the CPU with --threads threads; its time per question counts everything after the paragraphs were
indexed, and indexing is timed apart. The reading model answers from the paragraph each strategy ranks first, with
the greedy decoding of eval_qa.py. BM25 must give the stored ranks and the reading model the stored answers before
anything is written, so a change of machine or library cannot pass as an effect of the search.
"""

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import sentence_transformers
import torch
from datasets import load_dataset
from sentence_transformers import CrossEncoder, SentenceTransformer

sys.path.insert(0, str(Path(__file__).parent))

from eval_qa import SQUAD_REVISION, answer, fit, percent  # noqa: E402
from pocketchat.chat_format import END, USER  # noqa: E402
from pocketchat.checkpoint import load_model  # noqa: E402
from pocketchat.qa import contains, encode, exact, f1  # noqa: E402
from pocketchat.retrieval import BM25, DenseIndex, fuse, mrr, rank_of, recall_at, rerank  # noqa: E402

BASELINE = "evals/qa_sft_read_bm25.json"
EMBEDDER = ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
RERANKER = ("cross-encoder/ms-marco-MiniLM-L6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a")
# the instruction from the model card; passages are embedded without one
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
STRATEGIES = ("bm25", "dense", "hybrid", "bm25+rerank", "hybrid+rerank")
KS = (1, 3, 5, 10, 20)


def interval(diffs: list[float], n: int = 10_000, seed: int = 0) -> list[float]:
    """95% bootstrap interval of a mean difference, drawing the questions again with replacement."""
    d = np.asarray(diffs, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    return [float(x) for x in np.percentile(d[draws].mean(axis=1), [2.5, 97.5])]


def mean(xs) -> float | None:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def summarize(rs: list[dict], base: list[dict]) -> dict:
    ranks = [r["rank"] for r in rs]
    ms = [r["ms"] for r in rs]
    right = [r for r in rs if r["rank"] == 1]
    wrong = [r for r in rs if r["rank"] != 1]
    pairs = list(zip(rs, base))
    return {
        "recall": {k: recall_at(ranks, k) for k in KS}, "mrr": mrr(ranks),
        **{k: mean(r[k] for r in rs) for k in ("exact", "f1", "contains")},
        "right_paragraph": {"n": len(right), "exact": mean(r["exact"] for r in right)},
        "wrong_paragraph": {"n": len(wrong), "exact": mean(r["exact"] for r in wrong)},
        "ms_median": statistics.median(ms), "ms_p90": statistics.quantiles(ms, n=10)[-1],
        "against_bm25": {
            "now_right": sum(r["rank"] == 1 and b["rank"] != 1 for r, b in pairs),
            "now_wrong": sum(r["rank"] != 1 and b["rank"] == 1 for r, b in pairs),
            "exact_gained": int(sum(r["exact"] > b["exact"] for r, b in pairs)),
            "exact_lost": int(sum(r["exact"] < b["exact"] for r, b in pairs)),
            "exact_difference_95": interval([r["exact"] - b["exact"] for r, b in pairs]),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="retrieval_hybrid")
    ap.add_argument("--rerank-top", type=int, default=20)
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out-dir", default="evals")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    baseline = json.load(open(BASELINE, encoding="utf-8"))
    settings = baseline["settings"]
    stored = {a["id"]: a for a in baseline["answers"] if a["mode"] == "retrieved"}
    rows = list(load_dataset("rajpurkar/squad", split="validation", revision=SQUAD_REVISION))
    squad = {r["id"]: r for r in rows}
    questions = [squad[i] for i in stored]
    paragraphs = list(dict.fromkeys(r["context"] for r in rows))
    position = {p: i for i, p in enumerate(paragraphs)}
    if len(paragraphs) != settings["retrieval"]["paragraphs"]:
        sys.exit(f"{len(paragraphs)} paragraphs, {BASELINE} has {settings['retrieval']['paragraphs']}")

    def text(i: int | None) -> str:
        return "" if i is None else paragraphs[i]

    start = time.perf_counter()
    bm25 = BM25(paragraphs)
    indexing = {"bm25": time.perf_counter() - start}
    embedder = SentenceTransformer(EMBEDDER[0], revision=EMBEDDER[1], device="cpu")
    start = time.perf_counter()
    dense = DenseIndex(paragraphs, lambda texts: embedder.encode(texts, batch_size=32), QUERY_PREFIX)
    indexing["dense"] = time.perf_counter() - start
    reranker = CrossEncoder(RERANKER[0], revision=RERANKER[1], device="cpu")

    def score(pairs):
        return reranker.predict(pairs, batch_size=32)

    def hybrid(q):
        return fuse([bm25.search(q), dense.search(q)], args.rrf_k)

    search = {
        "bm25": bm25.search,
        "dense": dense.search,
        "hybrid": hybrid,
        "bm25+rerank": lambda q: rerank(q, bm25.search(q), paragraphs, score, args.rerank_top),
        "hybrid+rerank": lambda q: rerank(q, hybrid(q), paragraphs, score, args.rerank_top),
    }
    for f in search.values():
        f(questions[0]["question"])  # the first call of a model is slower; keep it out of the times

    found = {s: [] for s in STRATEGIES}
    for s in STRATEGIES:
        for r in questions:
            start = time.perf_counter()
            ranking = search[s](r["question"])
            ms = 1000 * (time.perf_counter() - start)
            found[s].append({"id": r["id"], "first": ranking[0] if ranking else None,
                             "rank": rank_of(ranking, position[r["context"]]), "ms": ms})
    for f in found["bm25"]:
        a = stored[f["id"]]
        if f["rank"] != a["rank"] or not text(f["first"]).startswith(a["retrieved"]):
            sys.exit(f"BM25 differs from {BASELINE} on question {f['id']}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, _ = load_model(baseline["ckpt"], device)
    budget = model.cfg.seq_len - settings["max_new"]
    stop = {tok.special_tokens[END], tok.special_tokens[USER]}
    read = {}
    for s in STRATEGIES:
        for r, f in zip(questions, found[s]):
            key = (r["id"], f["first"])
            if key not in read:
                context, cut = fit(tok, r["question"], text(f["first"]), "chat", budget)
                a, confidence = answer(model, tok, encode(tok, r["question"], context, "chat"), "chat",
                                       settings["max_new"], stop, device)
                refs = r["answers"]["text"]
                read[key] = {"answer": a, "exact": exact(a, refs), "f1": f1(a, refs),
                             "contains": contains(a, refs), "confidence": confidence, "cut": cut}
            f.update(read[key])
        if s == "bm25" and any(f["answer"] != stored[f["id"]]["answer"] for f in found[s]):
            sys.exit(f"the reading model does not give the answers stored in {BASELINE}")

    summary = {s: summarize(found[s], found["bm25"]) for s in STRATEGIES}
    open_book = baseline["summary"]["open"]["exact"]
    reading_device = torch.cuda.get_device_name() if device == "cuda" else "cpu"
    run = {"baseline": BASELINE, "ckpt": baseline["ckpt"],
           "settings": {"n": len(questions), "paragraphs": len(paragraphs), "decoding": settings["decoding"],
                        "max_new": settings["max_new"], "squad_revision": SQUAD_REVISION,
                        "embedder": EMBEDDER, "query_prefix": QUERY_PREFIX, "reranker": RERANKER,
                        "rerank_top": args.rerank_top, "rrf_k": args.rrf_k, "bm25": {"k1": bm25.k1, "b": bm25.b},
                        "search_device": "cpu", "threads": args.threads, "cpu": platform.processor(),
                        "reading_device": reading_device, "torch": torch.__version__,
                        "sentence_transformers": sentence_transformers.__version__},
           "indexing_seconds": indexing, "open_book_exact": open_book, "summary": summary,
           "questions": found}
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(run, indent=1), encoding="utf-8")

    md = [f"# {args.name}", "",
          f"`{baseline['ckpt']}`, the {len(questions)} questions and {len(paragraphs)} paragraphs of `{BASELINE}`, "
          f"greedy. With the right paragraph handed over (open book): {open_book:.1%} exact.", "",
          "| Search | Top 1 | Top 3 | Top 5 | Top 10 | Top 20 | MRR | Exact | Exact, right paragraph (n) "
          "| Exact, wrong paragraph (n) | ms per question, median / p90 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s, x in summary.items():
        recall = " | ".join(f"{x['recall'][k]:.1%}" for k in KS)
        right, wrong = x["right_paragraph"], x["wrong_paragraph"]
        md.append(f"| {s} | {recall} | {x['mrr']:.3f} | {x['exact']:.1%} | {percent(right['exact'])} ({right['n']}) "
                  f"| {percent(wrong['exact'])} ({wrong['n']}) | {x['ms_median']:.1f} / {x['ms_p90']:.1f} |")
    md += ["", "Against BM25, question by question:", "",
           "| Search | Right paragraph now | Wrong paragraph now | Exact gained | Exact lost "
           "| Exact difference (95% interval) |", "|---|---|---|---|---|---|"]
    for s, x in summary.items():
        if s == "bm25":
            continue
        c = x["against_bm25"]
        low, high = c["exact_difference_95"]
        md.append(f"| {s} | {c['now_right']} | {c['now_wrong']} | {c['exact_gained']} | {c['exact_lost']} "
                  f"| {x['exact'] - summary['bm25']['exact']:+.1%} ({low:+.1%} to {high:+.1%}) |")
    md += ["", f"Indexing the paragraphs: BM25 {indexing['bm25']:.1f} s, dense {indexing['dense']:.1f} s. Search on the "
           f"CPU with {args.threads} threads, reading on {reading_device}. Embedder `{EMBEDDER[0]}`, reranker "
           f"`{RERANKER[0]}` over the first {args.rerank_top} passages, RRF k = {args.rrf_k}."]
    (out / f"{args.name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
