import math

import numpy as np
import pytest

from pocketchat.retrieval import BM25, DenseIndex, fuse, mrr, rank_of, recall_at, rerank, words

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


VECTORS = {"north": [0, 1], "east": [1, 0], "north-east": [1, 1], "far north": [0, 5]}


def fake_embed(texts):
    return np.array([VECTORS[t] for t in texts], dtype=float)


def test_dense_ranks_by_cosine_not_by_vector_length():
    index = DenseIndex(["east", "north-east", "far north"], fake_embed)
    assert index.scores("north") == pytest.approx([0, 1 / math.sqrt(2), 1])
    assert index.search("north") == [2, 1, 0]
    assert index.search("north", k=1) == [2]


def test_dense_prefixes_queries_only_and_keeps_order_on_ties():
    seen = []

    def embed(texts):
        seen.extend(texts)
        return np.ones((len(texts), 2))

    index = DenseIndex(["a", "b", "c"], embed, query_prefix="query: ")
    assert index.search("x") == [0, 1, 2]
    assert seen == ["a", "b", "c", "query: x"]


def test_rrf_by_hand():
    # 0: 1/61; 1: 1/62 + 1/61; 2: 1/62. A passage missing from a ranking gets nothing from it
    assert fuse([[0, 1], [1, 2]], k=60) == [1, 0, 2]
    assert fuse([[0], [1]]) == [0, 1]


def test_rerank_reorders_only_the_top():
    score_of = {"p0": 0.1, "p1": 0.9, "p2": 0.5, "p3": 1.0}
    asked = []

    def score(pairs):
        asked.extend(q for q, _ in pairs)
        return [score_of[p] for _, p in pairs]

    assert rerank("q", [0, 1, 2, 3], ["p0", "p1", "p2", "p3"], score, top=3) == [1, 2, 0, 3]
    assert asked == ["q", "q", "q"]


def test_rank_recall_and_mrr_by_hand():
    assert rank_of([4, 7, 1], 7) == 2 and rank_of([4, 7], 1) is None
    ranks = [1, 2, None, 4]
    assert recall_at(ranks, 1) == 0.25 and recall_at(ranks, 3) == 0.5
    assert mrr(ranks) == pytest.approx((1 + 1 / 2 + 0 + 1 / 4) / 4)
