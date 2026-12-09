"""Grade eval_qa.py answers with a Claude model (LLM-as-judge) and compare with exact match.

    uv run python scripts/judge_qa.py sample
    uv run --group judge python scripts/judge_qa.py judge --model claude-haiku-5-5 --labeled --orders both --runs 2
    uv run --group judge python scripts/judge_qa.py judge --model claude-opus-5-5 --labeled
    uv run --group judge python scripts/judge_qa.py judge --model claude-haiku-5-5
    uv run python scripts/judge_qa.py report
    uv run python scripts/judge_qa.py export --model claude-code-haiku --out <folder>
    uv run python scripts/judge_qa.py import --out <folder>

The answers are the reading model's (evals/qa_sft_read_bm25.json, open book and retrieved paragraph)
and the chat model's, which answers in full sentences (evals/qa_sft_keep.json, open book). The same
answer to the same question is graded once. The judge always sees the paragraph the question was
written from, whatever paragraph the model read.

sample: 60 answers for hand labels in evals/judge/human_labels.txt, the same number from each
exact-match group, drawn with a fixed seed.
judge: calls the API only for verdicts not yet in evals/judge/judgments.jsonl, which keeps every
verdict with its token counts, and stops once --budget dollars are spent. The key comes from
ANTHROPIC_API_KEY or an `ant auth login` profile, never from a file. These models take no
temperature, so a verdict can change from one call to the next: --runs 2 measures how often, and
--orders both how often it changes when the answer comes before the references.
report: no API calls; writes evals/qa_judge.json and evals/qa_judge.md.

export and import grade without the API: export writes the pending calls in batches, with the judge's
instructions in system.txt, for graders such as Claude Code subagents, which write verdicts_NNN.jsonl
next to each batch_NNN.jsonl; import checks that every call got exactly one valid verdict and appends
them to evals/judge/judgments.jsonl, without token counts.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from pocketchat.judge import (EFFORT, ORDERS, PRICES, PROMPT_VERSION, SCHEMA, SYSTEM, VERDICTS, call_key,
                              cohen_kappa, confusion, cost, item_key, parse_verdict, read_labels, read_verdict_lines,
                              stratum, user_message, write_labels)

SQUAD_REVISION = "7b6d24c440a36b6815f21b70d25016731768db1f"  # the revision of scripts/eval_qa.py
EVALS = Path("evals")
LABELS = EVALS / "judge" / "human_labels.txt"
JUDGMENTS = EVALS / "judge" / "judgments.jsonl"
SETS = {("qa_sft_read_bm25", "open"): "reading model, open book",
        ("qa_sft_read_bm25", "retrieved"): "reading model, retrieved paragraph",
        ("qa_sft_keep", "open"): "chat model, open book"}
SAMPLE = {"qa_sft_read_bm25": {"exact": 12, "contains": 12, "overlap": 12, "no overlap": 12},
          "qa_sft_keep": {"contains": 6, "overlap": 3, "no overlap": 3}}
SHORT = 3


def load_rows() -> list[dict]:
    rows, files = [], {}
    for source, mode in SETS:
        if source not in files:
            files[source] = json.loads((EVALS / f"{source}.json").read_text(encoding="utf-8"))["answers"]
        rows += [{**a, "source": source, "key": item_key(a["id"], a["answer"])}
                 for a in files[source] if a["mode"] == mode]
    return rows


def unique(rows: list[dict]) -> dict[str, dict]:
    first = {}
    for r in rows:
        first.setdefault(r["key"], r)
    return first


def paragraphs(ids: set[str]) -> dict[str, str]:
    rows = load_dataset("rajpurkar/squad", split="validation", revision=SQUAD_REVISION)
    return {r["id"]: r["context"] for r in rows if r["id"] in ids}


def read_judgments() -> list[dict]:
    if not JUDGMENTS.exists():
        return []
    return [json.loads(line) for line in JUDGMENTS.read_text(encoding="utf-8").splitlines() if line]


def verdicts(judgments: list[dict], model: str, order: str = ORDERS[0], run: int = 0) -> dict[str, dict]:
    return {j["item"]: j for j in judgments if j["verdict"] is not None
            and (j["model"], j["prompt"], j["order"], j["run"]) == (model, PROMPT_VERSION, order, run)}


def sample(args) -> None:
    if LABELS.exists():
        sys.exit(f"{LABELS} already exists; delete it to draw a new sample")
    rng = random.Random(args.seed)
    items = list(unique(load_rows()).values())
    picked = []
    for source, counts in SAMPLE.items():
        for group, n in counts.items():
            picked += rng.sample([r for r in items if r["source"] == source and stratum(r) == group], n)
    rng.shuffle(picked)
    context = paragraphs({r["id"] for r in picked})
    LABELS.parent.mkdir(exist_ok=True)
    LABELS.write_text(write_labels([{**r, "paragraph": context[r["id"]]} for r in picked]), encoding="utf-8")
    print(f"{len(picked)} answers to label in {LABELS}")


def pending(args) -> tuple[dict, list[tuple[str, str, int]]]:
    items = unique(load_rows())
    if args.labeled:
        items = {k: items[k] for k in read_labels(LABELS.read_text(encoding="utf-8"))}
    orders = ORDERS if args.orders == "both" else ORDERS[:1]
    done = {j["call"] for j in read_judgments() if j["verdict"] is not None}
    todo = [(k, order, run) for k in items for order in orders for run in range(args.runs)
            if call_key(args.model, k, order, run) not in done]
    return items, todo


def judge(args) -> None:
    import anthropic  # only in the "judge" dependency group

    items, todo = pending(args)
    print(f"{len(todo)} calls to {args.model}, budget ${args.budget:.2f}")
    if not todo:
        return
    context = paragraphs({items[k]["id"] for k, _, _ in todo})
    client = anthropic.Anthropic()
    spent = 0.0
    JUDGMENTS.parent.mkdir(exist_ok=True)
    with JUDGMENTS.open("a", encoding="utf-8") as out:
        for k, order, run in todo:
            if spent >= args.budget:
                print("budget reached")
                break
            r = items[k]
            response = client.messages.create(
                model=args.model,
                max_tokens=2048,
                system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user_message(context[r["id"]], r["question"],
                                                                   r["references"], r["answer"], order)}],
                output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
            )
            u = response.usage
            usage = {"input": u.input_tokens, "output": u.output_tokens,
                     "cache_read": u.cache_read_input_tokens or 0, "cache_write": u.cache_creation_input_tokens or 0}
            spent += cost(args.model, usage)
            if response.stop_reason == "end_turn":
                verdict = parse_verdict(next(b.text for b in response.content if b.type == "text"))
            else:
                verdict = {"reason": f"stop reason {response.stop_reason}", "verdict": None}
                print(f"{k} {order} run {run}: {verdict['reason']}")
            record = {"call": call_key(args.model, k, order, run), "model": args.model, "prompt": PROMPT_VERSION,
                      "item": k, "order": order, "run": run, **verdict, "usage": usage}
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
    print(f"spent ${spent:.4f}")


def export(args) -> None:
    items, todo = pending(args)
    context = paragraphs({items[k]["id"] for k, _, _ in todo})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "system.txt").write_text(SYSTEM, encoding="utf-8")
    n = 0
    # a repeated call or the other order goes to another batch, so one grader never sees an answer twice
    for order in ORDERS:
        for run in range(args.runs):
            group = [k for k, o, r in todo if (o, r) == (order, run)]
            for start in range(0, len(group), args.size):
                n += 1
                lines = [json.dumps({"call": call_key(args.model, k, order, run),
                                     "message": user_message(context[items[k]["id"]], items[k]["question"],
                                                             items[k]["references"], items[k]["answer"], order)},
                                    ensure_ascii=False) for k in group[start:start + args.size]]
                (out / f"batch_{n:03}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(todo)} calls in {n} batches in {out}")


def import_verdicts(args) -> None:
    out = Path(args.out)
    done = {j["call"] for j in read_judgments() if j["verdict"] is not None}
    records = []
    for batch in sorted(out.glob("batch_*.jsonl")):
        calls = [json.loads(line)["call"] for line in batch.read_text(encoding="utf-8").splitlines() if line]
        answers = out / batch.name.replace("batch_", "verdicts_")
        found = read_verdict_lines(answers.read_text(encoding="utf-8"), set(calls))
        for call in calls:
            model, prompt, item, order, run = call.split("|")
            if call not in done:
                records.append({"call": call, "model": model, "prompt": prompt, "item": item, "order": order,
                                "run": int(run), **found[call], "usage": None})
    JUDGMENTS.parent.mkdir(exist_ok=True)
    with JUDGMENTS.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    print(f"{len(records)} verdicts added to {JUDGMENTS}")


def mean(values) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.1%}"


def num(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def group(r: dict) -> str:
    return f"{r['source']} · {stratum(r)}"


def example(r: dict, j: dict) -> str:
    return (f"- **Q:** {r['question']} · **references:** {' / '.join(r['references'])} · **answer:** {' '.join(r['answer'].split())} "
            f"· exact {r['exact']:.0f}, F1 {r['f1']:.2f} · judge: **{j['verdict']}**, {j['reason']}")


def against_labels(labels: dict, items: dict, graded: dict, three_verdicts: bool) -> dict:
    """How often a grader gives the hand label, over the labeled answers it graded."""
    keys = [k for k in labels if k in graded]
    human, other = [labels[k] for k in keys], [graded[k] for k in keys]
    right_h, right_o = [h == "correct" for h in human], [o == "correct" for o in other]
    s = {"n": len(keys), "agree_correct": mean(a == b for a, b in zip(right_h, right_o)),
         "kappa_correct": cohen_kappa(right_h, right_o) if keys else None,
         "by_group": {g: mean((labels[k] == "correct") == (graded[k] == "correct") for k in keys
                              if group(items[k]) == g) for g in sorted({group(items[k]) for k in keys})}}
    if three_verdicts and keys:
        s["agree"] = mean(a == b for a, b in zip(human, other))
        s["kappa"] = cohen_kappa(human, other)
        s["confusion"] = {f"hand {h} / judge {o}": n for (h, o), n in sorted(confusion(human, other).items())}
    return s


def changes(a: dict, b: dict, keys) -> float | None:
    return mean(a[k]["verdict"] != b[k]["verdict"] for k in keys if k in a and k in b)


def report(args) -> None:
    rows = load_rows()
    items = unique(rows)
    judgments = read_judgments()
    judged = verdicts(judgments, args.model)
    api = args.model in PRICES
    how = f"effort {EFFORT}" if api else "graded by Claude Code subagents, in batches of answers, without token counts"
    result = {"judge": {"model": args.model, "prompt": PROMPT_VERSION, "effort": EFFORT if api else None}, "sets": {}}
    md = ["# qa_judge", "",
          f"Judge `{args.model}` (prompt {PROMPT_VERSION}, {how}, scripts/judge_qa.py): every answer graded "
          "correct, partial or incorrect against the SQuAD references and the paragraph the question was written from.",
          "", "| Answers | Judged | Exact | F1 | Contains | Judge: correct | Judge: correct or partial |",
          "|---|---|---|---|---|---|---|"]
    for (source, mode), name in SETS.items():
        rs = [r for r in rows if (r["source"], r["mode"]) == (source, mode)]
        done = [(r, judged[r["key"]]) for r in rs if r["key"] in judged]
        s = {"n": len(rs), "judged": len(done), **{k: mean(r[k] for r in rs) for k in ("exact", "f1", "contains")},
             "judge_correct": mean(j["verdict"] == "correct" for _, j in done),
             "judge_correct_or_partial": mean(j["verdict"] != "incorrect" for _, j in done),
             "exact_vs_judge": {f"exact {e}": {v: sum(r["exact"] == e and j["verdict"] == v for r, j in done)
                                               for v in VERDICTS} for e in (1, 0)}}
        result["sets"][name] = s
        md.append(f"| {name} | {s['judged']} of {s['n']} | {pct(s['exact'])} | {pct(s['f1'])} | {pct(s['contains'])} "
                  f"| {pct(s['judge_correct'])} | {pct(s['judge_correct_or_partial'])} |")

    md += ["", "## Exact match against the judge", "",
           "| Answers | Exact match | Judge: correct | partial | incorrect |", "|---|---|---|---|---|"]
    for name, s in result["sets"].items():
        for e in (1, 0):
            m = s["exact_vs_judge"][f"exact {e}"]
            md.append(f"| {name} | {'right' if e else 'wrong'} | {m['correct']} | {m['partial']} | {m['incorrect']} |")

    pairs = [(r, judged[k]) for k, r in items.items() if k in judged]
    tests = {"exact match wrong, judge correct": lambda r, j: not r["exact"] and j["verdict"] == "correct",
             "exact match right, judge not correct": lambda r, j: r["exact"] and j["verdict"] != "correct",
             "F1 of 0.5 or more, judge incorrect": lambda r, j: r["f1"] >= 0.5 and j["verdict"] == "incorrect",
             "contains a reference, judge incorrect": lambda r, j: r["contains"] and j["verdict"] == "incorrect"}
    result["disagreements"] = {}
    md += ["", f"## Disagreements, over the {len(pairs)} distinct answers judged"]
    for title, test in tests.items():
        found = [(r, j) for r, j in pairs if test(r, j)]
        result["disagreements"][title] = [
            {k: r[k] for k in ("id", "source", "mode", "question", "references", "answer", "exact", "f1", "contains")}
            | {"verdict": j["verdict"], "reason": j["reason"]} for r, j in found]
        md += ["", f"### {title[0].upper()}{title[1:]}: {len(found)}", ""] + [example(r, j) for r, j in found[:args.examples]]

    labels = {k: v for k, v in read_labels(LABELS.read_text(encoding="utf-8")).items() if v} if LABELS.exists() else {}
    models = sorted({j["model"] for j in judgments})
    if labels:
        graders = {"exact match": ({k: "correct" if items[k]["exact"] else "incorrect" for k in labels}, False),
                   "F1 of 0.5 or more": ({k: "correct" if items[k]["f1"] >= 0.5 else "incorrect" for k in labels}, False),
                   "contains": ({k: "correct" if items[k]["contains"] else "incorrect" for k in labels}, False)}
        for m in models:
            graders[m] = ({k: j["verdict"] for k, j in verdicts(judgments, m).items()}, True)
        counts = Counter(labels.values())
        hand = result["hand_labels"] = {"n": len(labels), "labels": dict(counts), "graders": {}}
        md += ["", "## Graders against hand labels", "",
               f"{len(labels)} answers labeled by hand ({', '.join(f'{counts[v]} {v}' for v in VERDICTS)}), the same "
               "number from each exact-match group, so disagreements are over-represented next to the full set.", "",
               "| Grader | Graded | Correct or not: same as hand | kappa | Three verdicts: same as hand | kappa |",
               "|---|---|---|---|---|---|"]
        for g, (graded, three) in graders.items():
            s = hand["graders"][g] = against_labels(labels, items, graded, three)
            md.append(f"| {g} | {s['n']} | {pct(s['agree_correct'])} | {num(s['kappa_correct'])} "
                      f"| {pct(s.get('agree'))} | {num(s.get('kappa'))} |")
        groups = sorted({group(items[k]) for k in labels})
        md += ["", "Correct or not, same as hand, by group:", "",
               "| Group | Labeled | " + " | ".join(graders) + " |", "|---|---|" + "---|" * len(graders)]
        for g in groups:
            n = sum(group(items[k]) == g for k in labels)
            md.append(f"| {g} | {n} | " + " | ".join(pct(hand["graders"][x]["by_group"].get(g)) for x in graders) + " |")
        if models:
            md += ["", "## Known biases, on the hand-labeled answers", "",
                   "| Judge | Verdict changes with the answer before the references | Verdict changes on a second "
                   f"identical call | Says correct where the hand label is not: up to {SHORT} words | more than {SHORT} "
                   "words |", "|---|---|---|---|---|"]
        for m in models:
            v0 = verdicts(judgments, m)
            wrong = [k for k in labels if labels[k] != "correct" and k in v0]
            short = [k for k in wrong if len(items[k]["answer"].split()) <= SHORT]
            long = [k for k in wrong if len(items[k]["answer"].split()) > SHORT]
            b = hand["graders"][m]["biases"] = {
                "order_changes": changes(v0, verdicts(judgments, m, ORDERS[1]), labels),
                "repeat_changes": changes(v0, verdicts(judgments, m, run=1), labels),
                "lenient_short": mean(v0[k]["verdict"] == "correct" for k in short), "short_n": len(short),
                "lenient_long": mean(v0[k]["verdict"] == "correct" for k in long), "long_n": len(long)}
            md.append(f"| {m} | {pct(b['order_changes'])} | {pct(b['repeat_changes'])} "
                      f"| {pct(b['lenient_short'])} of {len(short)} | {pct(b['lenient_long'])} of {len(long)} |")

    result["cost"] = {}
    priced = [m for m in models if m in PRICES]
    if priced:
        md += ["", "## Cost", "", "| Model | Calls | Input | Cache read | Cache write | Output | Dollars |",
               "|---|---|---|---|---|---|---|"]
    for m in priced:
        js = [j for j in judgments if j["model"] == m]
        tokens = {t: sum(j["usage"][t] for j in js) for t in ("input", "output", "cache_read", "cache_write")}
        c = result["cost"][m] = {"calls": len(js), **tokens, "dollars": cost(m, tokens)}
        md.append(f"| {m} | {c['calls']} | {c['input']:,} | {c['cache_read']:,} | {c['cache_write']:,} | {c['output']:,} "
                  f"| ${c['dollars']:.2f} |")
    if priced:
        md += ["", "Every API call in evals/judge/judgments.jsonl, at the list prices in pocketchat/judge.py, "
               "without the Batch API."]
    unpriced = [m for m in models if m not in PRICES]
    if unpriced:
        md += ["", f"{', '.join(f'`{m}`' for m in unpriced)}: graded outside the API, with no token counts."]
    (EVALS / "qa_judge.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (EVALS / "qa_judge.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--seed", type=int, default=0)
    j = sub.add_parser("judge")
    j.add_argument("--model", choices=sorted(PRICES), default="claude-haiku-5-5")
    j.add_argument("--labeled", action="store_true", help="only the answers in the hand-label file")
    j.add_argument("--orders", choices=["one", "both"], default="one")
    j.add_argument("--runs", type=int, default=1)
    j.add_argument("--budget", type=float, default=2.0, help="dollars; no new call once this much is spent")
    r = sub.add_parser("report")
    r.add_argument("--model", default="claude-haiku-5-5", help="the judge of the main tables")
    r.add_argument("--examples", type=int, default=10, help="examples per disagreement in the Markdown")
    e = sub.add_parser("export")
    e.add_argument("--model", required=True, help="a name for the grader, such as claude-code-haiku")
    e.add_argument("--labeled", action="store_true", help="only the answers in the hand-label file")
    e.add_argument("--orders", choices=["one", "both"], default="one")
    e.add_argument("--runs", type=int, default=1)
    e.add_argument("--size", type=int, default=40, help="answers per batch")
    e.add_argument("--out", required=True)
    i = sub.add_parser("import")
    i.add_argument("--out", required=True)
    args = ap.parse_args()
    {"sample": sample, "judge": judge, "export": export, "import": import_verdicts, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
