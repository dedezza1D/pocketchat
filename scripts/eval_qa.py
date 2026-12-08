"""Measure whether answers are right: short-answer questions from SQuAD v1.1 (CC BY-SA 4.0).

    uv run python scripts/eval_qa.py --ckpt checkpoints/sft_reinit.pt --name qa_sft_reinit
    uv run python scripts/eval_qa.py --ckpt checkpoints/pretrain_final.pt --name qa_pretrain --format plain
    uv run python scripts/eval_qa.py --ckpt checkpoints/sft_read.pt --name qa_sft_read_bm25 --modes open,retrieved

Each question is asked in every mode, with the same greedy decoding:
- closed book: the question alone, so the answer has to come from what the model learned;
- open book: the Wikipedia paragraph the answer comes from, then the question;
- retrieved: the paragraph BM25 (pocketchat/retrieval.py) ranks first among all the paragraphs of the
  validation split, found from the question alone. When it is too long for the prompt, its end is cut.

Questions come from the validation split, one per paragraph, drawn with a fixed seed and kept only
when the longest prompt still leaves room for the answer, so every checkpoint gets the same set.
Scores are exact match, F1 and "contains" (pocketchat/qa.py). --format plain asks a pretrained model
with "Question: ... Answer:" text and stops at the end of the line.

Every answer also gets a confidence: the probability the model gives to the tokens it wrote, end
token included. The report groups answers by confidence to show whether it predicts being right.
"""

import argparse
import json
import random
from pathlib import Path

import torch
from datasets import load_dataset

from pocketchat.chat_format import END, USER
from pocketchat.checkpoint import load_model
from pocketchat.qa import contains, encode, exact, f1
from pocketchat.retrieval import BM25

# the dataset revision the published results were measured on; datasets on the Hub can change
SQUAD_REVISION = "7b6d24c440a36b6815f21b70d25016731768db1f"
MODES = ("closed", "open", "retrieved")
LABELS = {"closed": "closed book", "open": "open book", "retrieved": "retrieved paragraph"}
CONFIDENCE_BINS = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)


def select(rows: list[dict], tok, n: int, seed: int, budget: int) -> list[dict]:
    """n questions from different paragraphs whose longest prompt fits in `budget` tokens."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    seen, picked = set(), []
    for i in order:
        r = rows[i]
        if r["context"] in seen:
            continue
        longest = max(len(encode(tok, r["question"], r["context"], fmt)) for fmt in ("chat", "plain"))
        if longest > budget:
            continue
        seen.add(r["context"])
        picked.append(r)
        if len(picked) == n:
            break
    return picked


def fit(tok, question: str, context: str, fmt: str, budget: int) -> tuple[str, bool]:
    """The context, cut at a word boundary from the end if the prompt would not fit in `budget` tokens."""
    if len(encode(tok, question, context, fmt)) <= budget:
        return context, False
    parts = context.split(" ")
    lo, hi = 0, len(parts)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(encode(tok, question, " ".join(parts[:mid]), fmt)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return " ".join(parts[:lo]), True


def line_break_ids(tok) -> set[int]:
    """Tokens whose text contains a line break: a plain-text answer ends at the first one."""
    specials = set(tok.special_tokens.values())
    return {i for i in range(tok.vocab_size) if i not in specials and "\n" in tok.decode([i])}


@torch.no_grad()
def answer(model, tok, ids: list[int], fmt: str, max_new: int, stop: set[int], device: str) -> tuple[str, float]:
    x = torch.tensor([ids], device=device)
    with torch.autocast("cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16, enabled=device == "cuda"):
        out = model.generate(x, max_new, temperature=1.0, top_k=1, stop_ids=stop)
        logits, _ = model(out)
    new = out[0, x.shape[1]:]
    logp = torch.log_softmax(logits[0, x.shape[1] - 1:-1].float(), dim=-1)
    confidence = logp.gather(-1, new[:, None]).sum().exp().item()
    text = tok.decode([t for t in new.tolist() if t not in tok.special_tokens.values()])
    if fmt == "plain":
        text = text.split("\n")[0]
    return text.strip(), confidence


def by_confidence(rows: list[dict]) -> list[dict]:
    """How often answers are exactly right, for each confidence range."""
    groups = []
    for k, (low, high) in enumerate(zip(CONFIDENCE_BINS, CONFIDENCE_BINS[1:])):
        last = k == len(CONFIDENCE_BINS) - 2
        rs = [r for r in rows if low <= r["confidence"] < high or (last and r["confidence"] == high)]
        groups.append({"from": low, "to": high, "n": len(rs),
                       "exact": sum(r["exact"] for r in rs) / len(rs) if rs else None})
    return groups


def retrieval_scores(rows: list[dict]) -> dict:
    """How often BM25 ranks the right paragraph in the top 1, 3 and 5, and exact match when it does or not."""
    def top(n):
        return sum(1 for r in rows if r["rank"] is not None and r["rank"] <= n) / len(rows)

    def group(rs):
        return {"n": len(rs), "exact": sum(r["exact"] for r in rs) / len(rs) if rs else None}

    return {"top1": top(1), "top3": top(3), "top5": top(5), "cut": sum(r["cut"] for r in rows) / len(rows),
            "right_paragraph": group([r for r in rows if r["rank"] == 1]),
            "wrong_paragraph": group([r for r in rows if r["rank"] != 1])}


def percent(x: float | None) -> str:
    return "-" if x is None else f"{x:.1%}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--format", choices=["chat", "plain"], default="chat")
    ap.add_argument("--tokenizer", default=None, help="default: the tokenizer recorded in the checkpoint")
    ap.add_argument("--modes", default="closed,open", help=f"comma-separated, from {', '.join(MODES)}")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--out-dir", default="evals")
    args = ap.parse_args()
    modes = args.modes.split(",")
    if not set(modes) <= set(MODES):
        ap.error(f"--modes takes {', '.join(MODES)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, _ = load_model(args.ckpt, device, args.tokenizer)
    rows = list(load_dataset("rajpurkar/squad", split="validation", revision=SQUAD_REVISION))
    budget = model.cfg.seq_len - args.max_new
    questions = select(rows, tok, args.n, args.seed, budget)
    if args.format == "chat":
        stop = {tok.special_tokens[END], tok.special_tokens[USER]}
    else:
        stop = line_break_ids(tok) | {tok.special_tokens["<|endoftext|>"]}
    if "retrieved" in modes:
        paragraphs = list(dict.fromkeys(r["context"] for r in rows))
        position = {p: i for i, p in enumerate(paragraphs)}
        index = BM25(paragraphs)

    records, summary = [], {}
    for mode in modes:
        scores = {"exact": 0.0, "f1": 0.0, "contains": 0.0, "words": 0.0}
        mode_rows = []
        for r in questions:
            refs = r["answers"]["text"]
            extra = {}
            if mode == "closed":
                context = None
            elif mode == "open":
                context = r["context"]
            else:
                ranking = index.search(r["question"])
                gold = position[r["context"]]
                rank = ranking.index(gold) + 1 if gold in ranking else None
                context, cut = fit(tok, r["question"], paragraphs[ranking[0]] if ranking else "", args.format, budget)
                extra = {"rank": rank, "cut": cut, "retrieved": context}
            ids = encode(tok, r["question"], context, args.format)
            a, confidence = answer(model, tok, ids, args.format, args.max_new, stop, device)
            row = {"mode": mode, "id": r["id"], "question": r["question"], "references": sorted(set(refs)),
                   "answer": a, "exact": exact(a, refs), "f1": f1(a, refs), "contains": contains(a, refs),
                   "confidence": confidence, **extra}
            records.append(row)
            mode_rows.append(row)
            for k in ("exact", "f1", "contains"):
                scores[k] += row[k]
            scores["words"] += len(a.split())
        summary[mode] = {k: v / len(questions) for k, v in scores.items()}
        summary[mode]["by_confidence"] = by_confidence(mode_rows)
        if mode == "retrieved":
            summary[mode]["retrieval"] = retrieval_scores(mode_rows)

    settings = {"n": len(questions), "seed": args.seed, "max_new": args.max_new, "format": args.format,
                "decoding": "greedy", "squad_revision": SQUAD_REVISION}
    if "retrieved" in modes:
        settings["retrieval"] = {"method": "bm25", "k1": index.k1, "b": index.b, "paragraphs": len(paragraphs)}
    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(
        {"ckpt": args.ckpt, "settings": settings, "summary": summary, "answers": records}, indent=1), encoding="utf-8")
    md = [f"# {args.name}", "", f"`{args.ckpt}`, {len(questions)} SQuAD v1.1 validation questions, greedy, "
          f"format {args.format}", "", "| Mode | Exact | F1 | Contains | Words per answer |", "|---|---|---|---|---|"]
    for mode, s in summary.items():
        md.append(f"| {LABELS[mode]} | {s['exact']:.1%} | {s['f1']:.1%} | {s['contains']:.1%} | {s['words']:.1f} |")
    if "retrieved" in summary:
        rs = summary["retrieved"]["retrieval"]
        right, wrong = rs["right_paragraph"], rs["wrong_paragraph"]
        md += ["", f"BM25 over {len(paragraphs)} paragraphs ranks the right one first for {rs['top1']:.1%} of the "
               f"questions, in the top 3 for {rs['top3']:.1%} and in the top 5 for {rs['top5']:.1%}; "
               f"{rs['cut']:.1%} of the retrieved paragraphs were cut to fit.", "",
               "| Retrieved paragraph | Questions | Exact |", "|---|---|---|",
               f"| right | {right['n']} | {percent(right['exact'])} |",
               f"| wrong | {wrong['n']} | {percent(wrong['exact'])} |"]
    md += ["", "Exact match by confidence (probability of the answer the model wrote):", "",
           "| Mode | Confidence | Answers | Exact |", "|---|---|---|---|"]
    for mode, s in summary.items():
        for g in s["by_confidence"]:
            md.append(f"| {LABELS[mode]} | {g['from']:.0%}–{g['to']:.0%} | {g['n']} | {percent(g['exact'])} |")
    md += ["", "The first 20 questions in each mode:", ""]
    for mode in modes:
        for r in [x for x in records if x["mode"] == mode][:20]:
            md += [f"**{r['mode']} · Q:** {r['question']}", "", f"**A:** {r['answer']}", "",
                   f"*references: {' / '.join(r['references'])} · exact {r['exact']:.0f} · f1 {r['f1']:.2f} · "
                   f"contains {r['contains']:.0f} · confidence {r['confidence']:.2f}*", "", "---", ""]
    (out / f"{args.name}.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({"ckpt": args.ckpt, **{m: {k: v for k, v in s.items() if k != "by_confidence"}
                                            for m, s in summary.items()}}, indent=1))


if __name__ == "__main__":
    main()
