"""Hybrid retriever: BM25 + dense embeddings fused with Reciprocal Rank Fusion."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class SearchResult:
    doc_id: int
    text: str
    score: float


class HybridRetriever:
    def __init__(self, docs: list[str], model=None, rrf_k: int = 60) -> None:
        if not docs:
            raise ValueError("docs must be a non-empty list")
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.docs = docs
        self.model = model
        self.rrf_k = rrf_k
        self.bm25 = BM25Okapi([tokenize(d) for d in docs])
        # Normalised vectors -> dot product == cosine similarity
        self.doc_vecs = np.asarray(model.encode(docs, normalize_embeddings=True))

    def _bm25_ranking(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return np.argsort(-scores)[:n].tolist()

    def _dense_ranking(self, query: str, n: int) -> list[int]:
        q_vec = np.asarray(self.model.encode([query], normalize_embeddings=True))[0]
        scores = self.doc_vecs @ q_vec
        return np.argsort(-scores)[:n].tolist()

    def search(self, query: str, top_k: int = 3, candidates: int = 20) -> list[SearchResult]:
        n = min(candidates, len(self.docs))
        fused: dict[int, float] = {}
        for ranking in (self._bm25_ranking(query, n), self._dense_ranking(query, n)):
            for rank, doc_id in enumerate(ranking, start=1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [SearchResult(i, self.docs[i], round(s, 4)) for i, s in best]
