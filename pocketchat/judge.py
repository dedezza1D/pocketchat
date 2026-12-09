"""Grading short answers with a language model (LLM-as-judge), to compare with exact match.

The judge gets the SQuAD paragraph, the question, the reference answers and the answer to grade, and
returns JSON with a one-sentence reason and a verdict: correct, partial or incorrect. Hand labels
follow the same RULES, so a person and the judge grade the same thing. The API calls are in
scripts/judge_qa.py; nothing here needs a key or the network.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter

VERDICTS = ("correct", "partial", "incorrect")
ORDERS = ("references_first", "answer_first")
EFFORT = "low"

RULES = """\
correct: the answer means the same as one of the reference answers. Other wording, a fuller or shorter
name for the same thing, articles, units and a few extra words that the paragraph supports are fine.
partial: the answer contains a right answer but adds something wrong or competing, or it is clearly
less or more specific than the question asks: a range of years when one year is asked, a list where
only one item is right, the right number with the wrong unit.
incorrect: no right answer, a different thing from every reference, an answer to another question,
or empty or repeated text.
Grade the meaning, not the wording or the length. The reference answers decide; the paragraph only
helps to tell whether different words name the same thing as a reference."""

SYSTEM = f"""\
You grade answers to reading questions from the SQuAD dataset. You get a paragraph, a question
written from it, the reference answers people wrote (any one of them is right) and an answer to
grade, written by a small language model. Give one verdict:

{RULES}

Invented examples:
- Question: In what year did the bridge open? References: 1931 | Answer: in 1931 -> correct
- Question: Who designed the station? References: Ana Lima | Lima | Answer: the architect Ana Lima -> correct
- Question: When was the treaty signed? References: 1648 | Answer: 1618 to 1648 -> partial
- Question: Which two rivers meet at the town? References: the Ord and the Lune | Answer: the Ord -> partial
- Question: How long is the canal? References: 42 km | Answer: 24 km -> incorrect
- Question: Who won the final? References: the Rovers | Answer: the final was played in May -> incorrect

Write the reason first, in one short sentence, then the verdict."""

SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "verdict": {"type": "string", "enum": list(VERDICTS)}},
    "required": ["reason", "verdict"],
    "additionalProperties": False,
}

# a saved verdict is reused only while the prompt that produced it is unchanged
PROMPT_VERSION = hashlib.sha256(SYSTEM.encode()).hexdigest()[:8]

# list prices in dollars per million tokens (input, output, cache read, 5-minute cache write), December 2026
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
}

LABEL_WORDS = {"c": "correct", "p": "partial", "i": "incorrect", **{v: v for v in VERDICTS}}

LABEL_HELP = "\n".join(
    ["# Hand labels for the LLM judge (scripts/judge_qa.py).",
     '# After each "label:" write c (correct), p (partial) or i (incorrect), without looking at exact match',
     "# or at the judge. The rules are the ones the judge gets:", "#"]
    + [f"# {line}" for line in RULES.splitlines()]) + "\n\n"


def user_message(paragraph: str, question: str, references: list[str], answer: str,
                 order: str = "references_first") -> str:
    if order not in ORDERS:
        raise ValueError(f"unknown order {order!r}")
    refs = f"Reference answers: {' | '.join(references)}"
    graded = f"Answer to grade: {answer or '(no answer)'}"
    lines = [refs, graded] if order == "references_first" else [graded, refs]
    return "\n".join([f"Paragraph:\n{paragraph}", "", f"Question: {question}", *lines])


def item_key(question_id: str, answer: str) -> str:
    """The same answer to the same question gets one key, whichever results file it comes from."""
    return hashlib.sha256(f"{question_id}\n{answer}".encode()).hexdigest()[:12]


def call_key(model: str, item: str, order: str, run: int) -> str:
    return f"{model}|{PROMPT_VERSION}|{item}|{order}|{run}"


def parse_verdict(text: str) -> dict:
    data = json.loads(text)
    if not isinstance(data, dict) or data.get("verdict") not in VERDICTS or not isinstance(data.get("reason"), str):
        raise ValueError(f"not a verdict: {text!r}")
    return {"reason": data["reason"], "verdict": data["verdict"]}


def read_verdict_lines(text: str, calls: set[str]) -> dict[str, dict]:
    """Verdicts written one JSON object per line by a grader outside the API; each call answered exactly once."""
    found = {}
    for line in filter(str.strip, text.splitlines()):
        call = json.loads(line).get("call")
        if call not in calls or call in found:
            raise ValueError(f"unexpected or repeated call {call!r}")
        found[call] = parse_verdict(line)
    if len(found) < len(calls):
        raise ValueError(f"{len(calls) - len(found)} calls without a verdict")
    return found


def stratum(row: dict) -> str:
    """The group exact match, "contains" and F1 put an answer in; the hand-labeled sample draws from each."""
    if row["exact"]:
        return "exact"
    if row["contains"]:
        return "contains"
    return "overlap" if row["f1"] > 0 else "no overlap"


def cost(model: str, usage: dict) -> float:
    kinds = ("input", "output", "cache_read", "cache_write")
    return sum(usage[k] * price for k, price in zip(kinds, PRICES[model])) / 1e6


def confusion(a: list, b: list) -> Counter:
    return Counter(zip(a, b))


def cohen_kappa(a: list, b: list) -> float:
    """Agreement between two graders beyond what their label frequencies would give by chance."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca) / n ** 2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def _one_line(text: str) -> str:
    return text.replace("\n", "\\n")


def write_labels(items: list[dict]) -> str:
    blocks = [f"## {n} · {it['key']}\nQuestion: {_one_line(it['question'])}\n"
              f"References: {' | '.join(it['references'])}\nAnswer: {_one_line(it['answer'])}\n"
              f"Paragraph: {_one_line(it['paragraph'])}\nlabel:\n" for n, it in enumerate(items, 1)]
    return LABEL_HELP + "\n".join(blocks)


def read_labels(text: str) -> dict[str, str | None]:
    """Hand labels by answer key; None where the label is still blank."""
    labels, key = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            key = line.rsplit("·", 1)[1].strip()
        elif line.startswith("label:") and key is not None:
            value = line[len("label:"):].strip().lower()
            if value and value not in LABEL_WORDS:
                raise ValueError(f"label {value!r} for {key}: write c, p or i")
            labels[key] = LABEL_WORDS.get(value)
            key = None
    return labels
