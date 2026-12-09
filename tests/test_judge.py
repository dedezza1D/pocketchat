import pytest

from pocketchat.judge import (ORDERS, PROMPT_VERSION, RULES, SCHEMA, SYSTEM, VERDICTS, call_key, cohen_kappa,
                              confusion, cost, item_key, parse_verdict, read_labels, read_verdict_lines, stratum,
                              user_message, write_labels)

PARAGRAPH = "The bridge opened in 1931."


def test_user_message_has_every_part_and_the_order_only_moves_the_answer():
    first = user_message(PARAGRAPH, "When did it open?", ["1931", "in 1931"], "1931").splitlines()
    swapped = user_message(PARAGRAPH, "When did it open?", ["1931", "in 1931"], "1931", "answer_first").splitlines()
    assert first[:2] == ["Paragraph:", PARAGRAPH] and "Question: When did it open?" in first
    refs, answer = "Reference answers: 1931 | in 1931", "Answer to grade: 1931"
    assert first.index(refs) < first.index(answer) and swapped.index(answer) < swapped.index(refs)
    assert sorted(first) == sorted(swapped)


def test_user_message_marks_an_empty_answer_and_rejects_an_unknown_order():
    assert user_message(PARAGRAPH, "q", ["a"], "").endswith("Answer to grade: (no answer)")
    with pytest.raises(ValueError):
        user_message(PARAGRAPH, "q", ["a"], "a", "shuffled")


def test_parse_verdict_takes_the_schema_and_nothing_else():
    assert parse_verdict('{"reason": "Same year.", "verdict": "correct"}') == {"reason": "Same year.", "verdict": "correct"}
    for bad in ('{"reason": "x", "verdict": "right"}', '{"verdict": "correct"}', "correct", "[]"):
        with pytest.raises(ValueError):
            parse_verdict(bad)
    assert SCHEMA["properties"]["verdict"]["enum"] == list(VERDICTS)


def test_keys_change_with_everything_that_can_change_a_verdict():
    k = item_key("q1", "1931")
    assert k == item_key("q1", "1931") and k != item_key("q1", "in 1931") and k != item_key("q2", "1931")
    calls = {call_key(model, k, order, run) for model in ("a", "b") for order in ORDERS for run in (0, 1)}
    assert len(calls) == 8 and all(PROMPT_VERSION in c for c in calls)


def test_stratum_checks_exact_then_contains_then_overlap():
    assert stratum({"exact": 1.0, "contains": 1.0, "f1": 1.0}) == "exact"
    assert stratum({"exact": 0.0, "contains": 1.0, "f1": 0.5}) == "contains"
    assert stratum({"exact": 0.0, "contains": 0.0, "f1": 0.2}) == "overlap"
    assert stratum({"exact": 0.0, "contains": 0.0, "f1": 0.0}) == "no overlap"


def test_cohen_kappa_worked_by_hand():
    a = ["correct"] * 6 + ["incorrect"] * 4
    b = ["correct"] * 5 + ["incorrect"] * 5
    # same verdict on 9 of 10; by chance 0.6 * 0.5 + 0.4 * 0.5 = 0.5
    assert cohen_kappa(a, b) == pytest.approx((0.9 - 0.5) / (1 - 0.5))
    assert cohen_kappa(a, a) == 1.0
    assert confusion(a, b) == {("correct", "correct"): 5, ("correct", "incorrect"): 1, ("incorrect", "incorrect"): 4}


def test_cost_counts_cached_tokens_at_their_own_price():
    usage = {"input": 1_000_000, "output": 1_000_000, "cache_read": 1_000_000, "cache_write": 1_000_000}
    assert cost("claude-haiku-5-5", usage) == pytest.approx(0.10 + 0.50 + 0.01 + 0.125)


def test_hand_labels_round_trip_blank_labels_stay_unlabeled():
    items = [{"key": "k1", "question": "Q1?", "references": ["a"], "answer": "two\nlines", "paragraph": "P."},
             {"key": "k2", "question": "Q2?", "references": ["b", "c"], "answer": "b", "paragraph": "P."}]
    text = write_labels(items)
    assert "Answer: two\\nlines" in text and read_labels(text) == {"k1": None, "k2": None}
    marks = iter(["c", " Partial"])
    filled = "\n".join(f"label: {next(marks)}" if line == "label:" else line for line in text.splitlines())
    assert read_labels(filled) == {"k1": "correct", "k2": "partial"}
    with pytest.raises(ValueError):
        read_labels(filled.replace("label: c", "label: yes"))


def test_the_judge_and_the_hand_labels_get_the_same_rules():
    text = write_labels([])
    for line in RULES.splitlines():
        assert line in SYSTEM and f"# {line}" in text


def test_verdict_lines_need_one_valid_verdict_per_call():
    good = ('{"call": "a", "reason": "Same.", "verdict": "correct"}\n'
            '{"call": "b", "reason": "Other.", "verdict": "incorrect"}\n')
    assert read_verdict_lines(good, {"a", "b"}) == {"a": {"reason": "Same.", "verdict": "correct"},
                                                    "b": {"reason": "Other.", "verdict": "incorrect"}}
    first = good.splitlines()[0]
    for bad in (good.replace('"b"', '"c"'), good + first, first, good.replace("incorrect", "wrong")):
        with pytest.raises(ValueError):
            read_verdict_lines(bad, {"a", "b"})
