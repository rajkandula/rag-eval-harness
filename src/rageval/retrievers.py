"""Retrievers share one interface: search(query, k) -> [(doc_index, score), ...] best-first."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def top_k(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return [(int(i), float(scores[i])) for i in idx]


class ScoringRetriever:
    """Base for retrievers that score every document, then take the top k."""

    def scores(self, query: str) -> np.ndarray:
        raise NotImplementedError

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        return top_k(self.scores(query), k)


class BM25(ScoringRetriever):
    """Okapi BM25 with an inverted index. k1/b are the common defaults, not tuned on the test set."""

    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for i, doc in enumerate(docs):
            tf = Counter(tokenize(doc))
            lengths.append(sum(tf.values()))
            for term, count in tf.items():
                postings[term].append((i, count))

        n = len(docs)
        doc_len = np.array(lengths, dtype=np.float32)
        self.n_docs = n
        self.norm = k1 * (1 - b + b * doc_len / doc_len.mean())
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in postings.items()}
        self.postings = {
            t: (np.array([i for i, _ in p]), np.array([c for _, c in p], dtype=np.float32))
            for t, p in postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            idx, tf = self.postings[term]
            scores[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.norm[idx])
        return scores


class Dense(ScoringRetriever):
    """Bi-encoder: cosine similarity between a query embedding and precomputed document embeddings."""

    # BGE models are trained with this instruction on queries only.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, docs: list[str], model_name: str = "BAAI/bge-small-en-v1.5", cache_path: Path | None = None):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name)
        if cache_path and cache_path.exists():
            self.doc_vecs = np.load(cache_path)
        if not (cache_path and cache_path.exists()) or len(self.doc_vecs) != len(docs):
            self.doc_vecs = self._embed(docs)
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, self.doc_vecs)

    def _embed(self, texts: list[str]) -> np.ndarray:
        vecs = np.array(list(self.model.embed(texts)), dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def scores(self, query: str) -> np.ndarray:
        return self.doc_vecs @ self._embed([self.QUERY_PREFIX + query])[0]


class Hybrid:
    """Reciprocal Rank Fusion: score(d) = sum over retrievers of 1 / (rrf_k + rank of d).

    Uses ranks rather than raw scores, so BM25 and cosine scores need no calibration against each other.
    """

    def __init__(self, retrievers: list, depth: int = 100, rrf_k: int = 60):
        self.retrievers, self.depth, self.rrf_k = retrievers, depth, rrf_k

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        fused: dict[int, float] = defaultdict(float)
        for retriever in self.retrievers:
            for rank, (i, _) in enumerate(retriever.search(query, self.depth), start=1):
                fused[i] += 1.0 / (self.rrf_k + rank)
        return sorted(fused.items(), key=lambda item: -item[1])[:k]


class Reranked:
    """Second stage: a cross-encoder rescores the first stage's top `depth` candidates."""

    def __init__(self, first_stage, docs: list[str], model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2", depth: int = 50):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.first_stage, self.docs, self.depth = first_stage, docs, depth
        self.encoder = TextCrossEncoder(model_name)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        candidates = self.first_stage.search(query, max(k, self.depth))
        window, tail = candidates[: self.depth], candidates[self.depth :]
        scores = list(self.encoder.rerank(query, [self.docs[i] for i, _ in window]))
        reranked = [(window[j][0], float(scores[j])) for j in np.argsort(scores)[::-1]]
        # Keep first-stage order below the reranked window so recall@100 stays comparable.
        return (reranked + tail)[:k]
