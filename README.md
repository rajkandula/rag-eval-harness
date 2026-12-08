# rag-eval-harness

Eval-driven retrieval for RAG. Four retrieval strategies, one labeled benchmark, and numbers that say whether each change actually helped.

Most RAG demos pick a vector database and stop there. This project asks the question that decides answer quality first: **does the right document make it into the context window?** It measures that on a public benchmark, reports whether each improvement is statistically real, and looks at the queries every method gets wrong.

## What it measures

- **Benchmark:** [BEIR SciFact](https://github.com/beir-cellar/beir), 5,183 scientific abstracts and 300 test claims with expert relevance labels.
- **Methods:**
  - **BM25**, implemented from scratch with an inverted index (`src/rageval/retrievers.py`).
  - **Dense**, `BAAI/bge-small-en-v1.5` embeddings with cosine similarity, run locally through ONNX (fastembed).
  - **Hybrid**, BM25 and dense fused with Reciprocal Rank Fusion.
  - **Hybrid + rerank**, the hybrid top 50 rescored by a `ms-marco-MiniLM-L-6-v2` cross-encoder.
- **Metrics:** nDCG@10 (BEIR's headline metric), Recall@10, Recall@100, MRR@10, and median per-query latency.
- **Rigor:**
  - Metrics are unit-tested against hand-computed values.
  - Each method's gain over BM25 comes with a paired-bootstrap 95% confidence interval.
  - No parameter is tuned on the test split: BM25 uses k1=1.2, b=0.75, and RRF uses k=60.

## Results

300 test queries, 5,183 documents, CPU (Apple Silicon). Full report with failure analysis: [`results/RESULTS.md`](results/RESULTS.md).

| Method | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 latency |
|---|---|---|---|---|---|
| BM25 | 0.663 | 0.787 | 0.883 | 0.632 | 0.1 ms |
| Dense (bge-small) | **0.713** | **0.836** | 0.942 | **0.682** | 5.4 ms |
| Hybrid (RRF) | 0.707 | 0.819 | **0.965** | 0.678 | 6.1 ms |
| Hybrid + rerank (MiniLM) | 0.695 | 0.826 | **0.965** | 0.664 | 1,834 ms |

Gain in nDCG@10, with paired-bootstrap 95% CIs:

| Comparison | Δ nDCG@10 | 95% CI | Real? |
|---|---|---|---|
| Dense vs BM25 | +0.049 | [+0.014, +0.086] | Yes |
| Hybrid vs BM25 | +0.043 | [+0.022, +0.065] | Yes |
| Hybrid vs Dense | −0.006 | [−0.033, +0.021] | No, a tie |
| Rerank vs Hybrid | −0.011 | [−0.040, +0.018] | No, a tie at 300× the latency |

## Findings

1. **The harness reproduces published numbers.** The from-scratch BM25 scores 0.663 nDCG@10, against BEIR's published Elasticsearch BM25 at 0.665. That agreement is the check that the metrics and data loading are right before any other number is trusted.
2. **Dense retrieval beats BM25, but it isn't a strict upgrade.** It wins on 83 queries and loses on 51. Exact-term matches still matter for scientific vocabulary, such as gene names, drug names and acronyms.
3. **Hybrid is the safer default, even though it doesn't win on nDCG@10.** It ties dense on top-10 quality. It hurts only 22 queries versus BM25, compared with dense's 51, and it has the best Recall@100 (0.965). That matters when an LLM or reranker reads a wider context.
4. **The off-the-shelf reranker did not help.** A cross-encoder trained on MS MARCO web-search queries doesn't carry over to scientific claims. It added 1.8 s per query on CPU with no measurable gain. Measure a reranker on your own domain before shipping it.
5. **Some misses look like label problems, not retrieval problems.** 8 queries are missed by every method even at top 100. In several of them the labeled gold document has little visible connection to the claim (see `results/RESULTS.md`). Those are worth auditing by hand before chasing the last points of nDCG.

## Run it

Needs [uv](https://docs.astral.sh/uv/). Everything runs locally on CPU, and no API key is needed.

```bash
uv sync
uv run pytest -q
uv run python -I -m rageval.run
```

The first run downloads SciFact (8 MB) and two small ONNX models, then caches the document embeddings in `data/cache/`. Results go to `results/`:

- `RESULTS.md`: tables, significance tests, failure analysis.
- `summary.json`: one row of metrics per method.
- `per_query.csv`: every metric for every query and method, for your own slicing.

## Layout

```
src/rageval/data.py        download + load BEIR format
src/rageval/metrics.py     recall, MRR, nDCG, paired bootstrap
src/rageval/retrievers.py  BM25, Dense, Hybrid (RRF), Reranked
src/rageval/run.py         experiment runner + report
tests/                     metric and retriever unit tests
```

## Roadmap

1. **Generation evals.** Answer each claim with Claude using the retrieved abstracts, and require citations. Then score:
   - **Faithfulness:** is every sentence supported by a cited passage?
   - **Correctness:** does the answer match SciFact's SUPPORTS/REFUTES label?

   Use an LLM judge, and check it against about 50 hand-labeled answers before trusting it.
2. **End-to-end attribution.** Show how much of the answer-quality gap comes from retrieval misses versus generation errors.
3. **Cheaper reranking.** Sweep rerank depth (10/20/50) against nDCG and latency to find where the quality curve flattens.
4. **Query rewriting.** Have an LLM expand short claims into search queries, and measure it with the same harness.

## Data and license

The benchmark is SciFact (Wadden et al., 2020), distributed through BEIR (Thakur et al., 2021). It is downloaded at run time and not stored in this repo; see those projects for the data's terms. `results/RESULTS.md` quotes a few claims and paper titles from it in the failure analysis.

The code is under the [MIT License](LICENSE).
