"""Run every retriever over the SciFact test queries and write results/.

    uv run python -I -m rageval.run
"""

from __future__ import annotations

import csv
import json
import statistics
import time

from rageval.data import DATA_DIR, PROJECT_ROOT, Dataset, load
from rageval.metrics import mrr_at_k, ndcg_at_k, paired_bootstrap, recall_at_k
from rageval.retrievers import BM25, Dense, Hybrid, Reranked

RESULTS_DIR = PROJECT_ROOT / "results"
METRICS = ["ndcg@10", "recall@10", "recall@100", "mrr@10"]
BASELINE = "bm25"


def evaluate(retriever, data: Dataset) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    per_query, latencies_ms = {}, []
    for qid, text in data.queries.items():
        start = time.perf_counter()
        hits = retriever.search(text, 100)
        latencies_ms.append((time.perf_counter() - start) * 1000)
        ranked = [data.doc_ids[i] for i, _ in hits]
        relevant = data.qrels[qid]
        per_query[qid] = {
            "ndcg@10": ndcg_at_k(ranked, relevant, 10),
            "recall@10": recall_at_k(ranked, relevant, 10),
            "recall@100": recall_at_k(ranked, relevant, 100),
            "mrr@10": mrr_at_k(ranked, relevant, 10),
        }
    summary = {m: statistics.fmean(q[m] for q in per_query.values()) for m in METRICS}
    summary["p50_ms"] = statistics.median(latencies_ms)
    return summary, per_query


def write_report(data: Dataset, summaries: dict, per_query: dict) -> str:
    lines = [
        "# Results: BEIR SciFact test split",
        "",
        f"{len(data.queries)} queries, {len(data.docs):,} documents. Latency is median per query on CPU, top-100.",
        "",
        "| Method | nDCG@10 | Recall@10 | Recall@100 | MRR@10 | p50 latency (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for name, s in summaries.items():
        lines.append(
            f"| {name} | {s['ndcg@10']:.3f} | {s['recall@10']:.3f} | {s['recall@100']:.3f} "
            f"| {s['mrr@10']:.3f} | {s['p50_ms']:.1f} |"
        )

    lines += [
        "",
        f"## Is the gain real? nDCG@10 vs {BASELINE}, paired bootstrap (10k resamples)",
        "",
        "| Method | Δ nDCG@10 | 95% CI | Queries better / worse / tied |",
        "|---|---|---|---|",
    ]
    base = [per_query[BASELINE][q]["ndcg@10"] for q in data.queries]
    for name in summaries:
        if name == BASELINE:
            continue
        cand = [per_query[name][q]["ndcg@10"] for q in data.queries]
        mean, lo, hi = paired_bootstrap(base, cand)
        better = sum(c > b for b, c in zip(base, cand))
        worse = sum(c < b for b, c in zip(base, cand))
        lines.append(f"| {name} | {mean:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {better} / {worse} / {len(base) - better - worse} |")

    missed = [q for q in data.queries if all(per_query[m][q]["recall@100"] == 0 for m in summaries)]
    title_of = dict(zip(data.doc_ids, data.titles))
    lines += [
        "",
        "## Failure analysis: queries no method retrieves in its top 100",
        "",
        f"{len(missed)} of {len(data.queries)} queries. First five, with the gold document's title:",
        "",
    ]
    for qid in missed[:5]:
        gold = "; ".join(title_of.get(d, d) for d in data.qrels[qid])
        lines.append(f"- **Query:** {data.queries[qid]}  \n  **Gold:** {gold}")
    return "\n".join(lines) + "\n"


def main() -> None:
    data = load()
    bm25 = BM25(data.docs)
    dense = Dense(data.docs, cache_path=DATA_DIR / "cache" / "bge-small-en-v1.5.npy")
    hybrid = Hybrid([bm25, dense])
    retrievers = {
        "bm25": bm25,
        "dense (bge-small)": dense,
        "hybrid (RRF)": hybrid,
        "hybrid + rerank (MiniLM)": Reranked(hybrid, data.docs),
    }

    summaries, per_query = {}, {}
    for name, retriever in retrievers.items():
        summaries[name], per_query[name] = evaluate(retriever, data)
        print(f"{name:28s} nDCG@10={summaries[name]['ndcg@10']:.3f}  p50={summaries[name]['p50_ms']:.1f}ms")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    with open(RESULTS_DIR / "per_query.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["query_id", "method", *METRICS])
        for name, queries in per_query.items():
            for qid, scores in queries.items():
                writer.writerow([qid, name, *(f"{scores[m]:.4f}" for m in METRICS)])
    (RESULTS_DIR / "RESULTS.md").write_text(write_report(data, summaries, per_query))
    print(f"Wrote {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
