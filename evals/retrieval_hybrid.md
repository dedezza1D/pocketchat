# retrieval_hybrid

`checkpoints/sft_read.pt`, the 500 questions and 2067 paragraphs of `evals/qa_sft_read_bm25.json`, greedy. With the right paragraph handed over (open book): 20.8% exact.

| Search | Top 1 | Top 3 | Top 5 | Top 10 | Top 20 | MRR | Exact | Exact, right paragraph (n) | Exact, wrong paragraph (n) | ms per question, median / p90 |
|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 73.4% | 86.2% | 89.2% | 94.0% | 95.0% | 0.807 | 15.0% | 19.9% (367) | 1.5% (133) | 12.6 / 32.5 |
| dense | 69.6% | 85.4% | 90.2% | 94.6% | 96.8% | 0.787 | 14.8% | 20.4% (348) | 2.0% (152) | 64.1 / 98.5 |
| hybrid | 76.8% | 90.8% | 93.8% | 96.8% | 98.4% | 0.843 | 16.0% | 20.1% (384) | 2.6% (116) | 77.5 / 121.1 |
| bm25+rerank | 87.4% | 94.2% | 94.8% | 95.0% | 95.0% | 0.908 | 19.0% | 20.6% (437) | 7.9% (63) | 3027.7 / 7196.2 |
| hybrid+rerank | 88.4% | 96.8% | 97.8% | 98.0% | 98.4% | 0.926 | 19.2% | 20.8% (442) | 6.9% (58) | 2979.7 / 5962.2 |

Against BM25, question by question:

| Search | Right paragraph now | Wrong paragraph now | Exact gained | Exact lost | Exact difference (95% interval) |
|---|---|---|---|---|---|
| dense | 59 | 78 | 17 | 18 | -0.2% (-2.4% to +2.2%) |
| hybrid | 42 | 25 | 11 | 6 | +1.0% (-0.6% to +2.6%) |
| bm25+rerank | 82 | 12 | 24 | 4 | +4.0% (+2.0% to +6.0%) |
| hybrid+rerank | 87 | 12 | 25 | 4 | +4.2% (+2.2% to +6.4%) |

Indexing the paragraphs: BM25 0.7 s, dense 757.1 s. Search on the CPU with 2 threads, reading on NVIDIA GeForce RTX 4060 Laptop GPU. Embedder `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L6-v2` over the first 20 passages, RRF k = 60.
