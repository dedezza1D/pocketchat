import math

import pytest

from pocketchat.retrieval import BM25, words

PASSAGES = ["the cat sat", "the dog sat on the mat", "cats and dogs"]


def test_bm25_score_is_the_formula_worked_by_hand():
    # "cat" is only in the first passage (3 words; the average is 4); "cats" is another word
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    expected = idf * 1 * (1.5 + 1) / (1 + 1.5 * (1 - 0.75 + 0.75 * 3 / 4))
    assert BM25(PASSAGES).scores("cat") == {0: pytest.approx(expected)}


def test_bm25_rare_words_count_more_and_each_query_word_counts_once():
    index = BM25(PASSAGES)
    assert index.idf["mat"] > index.idf["sat"]
    assert index.search("sat mat") == [1, 0]
    assert index.scores("cat cat") == index.scores("cat")


def test_bm25_a_match_in_a_shorter_passage_scores_higher():
    index = BM25(["x a", "x a b c d e f"])
    s = index.scores("x")
    assert s[0] > s[1] and index.search("x") == [0, 1]


def test_bm25_equal_scores_keep_the_passage_order():
    assert BM25(["same words", "other", "same words"]).search("same") == [0, 2]


def test_bm25_words_and_queries_with_no_match():
    assert words("Tesla's AC, 1943!") == ["tesla", "s", "ac", "1943"]
    index = BM25(PASSAGES)
    assert index.search("zebra") == []
    assert index.search("sat", k=1) == [0]
