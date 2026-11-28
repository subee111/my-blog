---
title: "Hybrid Search for RAG: Combining BM25 and Vector Embeddings in Python"
description: "Vector search misses exact keywords; BM25 misses meaning. Learn how to combine both with Reciprocal Rank Fusion in under 60 lines of Python."
pubDate: "2026-11-28"
---

If you've built a RAG system with pure vector search, you've probably hit this bug:

A user asks *"What does error E1047 mean?"* and your retriever returns a document about… network timeouts in general. The document that literally contains **"E1047"** is ranked fifth — or not at all.

This isn't a bug in your code. It's a fundamental limitation of embeddings. In this post, we'll fix it with **hybrid search**: combining classic keyword search (BM25) with semantic vector search, then merging the results using **Reciprocal Rank Fusion (RRF)**.

By the end, you'll have a production-ready `HybridRetriever` class in under 60 lines of Python.

## Why vector search alone isn't enough

Embedding models compress text into a dense vector that captures *meaning*. That's great for queries like:

> "Can I get my money back?" → matches *"Our refund policy allows returns within 30 days."*

No shared words, but the meaning matches. Keyword search would fail here.

But embeddings struggle with:

- **Exact identifiers** — error codes, product SKUs, invoice numbers (`E1047`, `INV-2291`)
- **Rare names and jargon** — a library name or internal acronym the embedding model never saw in training
- **Precise terms** — where "Python 3.12" and "Python 3.8" look almost identical to an embedding

These are exactly the cases where users expect a perfect match.

## Why keyword search alone isn't enough either

**BM25** is the ranking algorithm behind traditional search engines like Elasticsearch. It scores documents by how often query terms appear, weighted by how rare those terms are across the whole corpus.

BM25 nails `E1047` instantly. But it has no idea that "money back" and "refund" mean the same thing.

| Query type | BM25 (keyword) | Vector (semantic) |
|---|---|---|
| Exact codes / IDs | ✅ Excellent | ❌ Weak |
| Synonyms / paraphrases | ❌ Weak | ✅ Excellent |
| Rare jargon | ✅ Good | ⚠️ Inconsistent |
| Natural-language questions | ⚠️ Okay | ✅ Excellent |

The two methods fail in *opposite* places. So we run both and merge.

## The tricky part: merging two rankings

BM25 scores might range from 0 to 15. Cosine similarity ranges from -1 to 1. You can't just add them — the scales are completely different, and normalising them is fragile.

**Reciprocal Rank Fusion** sidesteps this by ignoring raw scores entirely and only using **rank positions**:

```
RRF_score(doc) = Σ  1 / (k + rank_in_list)
```

- `rank_in_list` is the document's position (1, 2, 3…) in each result list
- `k` is a smoothing constant, typically **60** (from the original RRF paper by Cormack et al., 2009)

A document ranked #1 by both methods gets the highest score. A document ranked #1 by one method and missing from the other still scores well. It's simple, robust, and needs no tuning to work well out of the box.

## Implementation

Install the dependencies:

```bash
pip install rank_bm25 sentence-transformers numpy
```

Here's the full retriever:

```python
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
```

### Design decisions worth noting

- **Injectable model.** Passing `model` in the constructor lets you swap embedding models (or use a stub in unit tests) without touching the class.
- **Normalised embeddings.** With `normalize_embeddings=True`, a plain dot product *is* cosine similarity — one matrix multiply scores the whole corpus.
- **Candidate pool.** Each retriever returns its top `candidates` results before fusion. Bigger pools improve recall at a small speed cost; 20–50 is a sensible range.
- **Same tokenizer everywhere.** BM25 is only as good as its tokenizer. Using one function for both indexing and querying avoids silent mismatches.

## Trying it out

```python
docs = [
    "Error E1047 occurs when the payment gateway times out.",
    "Our refund policy allows returns within 30 days of purchase.",
    "To reset your password, click 'Forgot password' on the login page.",
    "Customers can get their money back if they return items within a month.",
    "The payment service may fail when the network connection is slow.",
]

retriever = HybridRetriever(docs)

for q in ["what does error E1047 mean", "can I get a refund?"]:
    print(f"\nQuery: {q}")
    for r in retriever.search(q, top_k=2):
        print(f"  [{r.score}] {r.text}")
```

The `E1047` query now surfaces the exact-match document first (thanks to BM25), while the refund query pulls in both refund documents — including the one that never uses the word "refund" (thanks to embeddings).

Here's the actual output on my MacBook:

```text
Query: what does error E1047 mean
  [0.0328] Error E1047 occurs when the payment gateway times out.
  [0.032] Our refund policy allows returns within 30 days of purchase.

Query: can I get a refund?
  [0.0325] Customers can get their money back if they return items within a month.
  [0.0325] Our refund policy allows returns within 30 days of purchase.
```

![Terminal output of the hybrid search demo](../../assets/hybrid-demo.png)

The exact-match document wins the E1047 query, and both refund documents surface for the second query — including the one that never says "refund". (With only five documents, the second E1047 result is just the next-best leftover; on a real corpus that slot fills with genuinely related chunks.)

## Taking it to production

This in-memory version is perfect for prototypes and small corpora (up to tens of thousands of chunks). For larger systems:

1. **Use a database with native hybrid search.** Qdrant, Weaviate, Elasticsearch/OpenSearch and PostgreSQL (with `pgvector` + full-text search) all support combining keyword and vector queries.
2. **Add a reranker.** Feed the top 20 fused results into a cross-encoder reranker (e.g. a `bge-reranker` model) and keep the best 3–5. This is often the single biggest quality boost after hybrid search.
3. **Measure, don't guess.** Build a small evaluation set of real queries with known correct documents and track **recall@k** before and after each change.
4. **Weight the lists if needed.** If your users mostly search by codes and IDs, multiply the BM25 contribution by a weight > 1 inside the fusion loop.

## Benchmark: does hybrid actually help?

Toy examples are convincing, but I wanted real numbers. I ran all three approaches on **SciFact** from the BEIR benchmark: 5,183 scientific abstracts and 300 real questions with human-labelled answers.

| Method | Recall@5 | Recall@10 | MRR@10 | ms/query |
| --- | --- | --- | --- | --- |
| BM25 only | 0.728 | 0.774 | 0.619 | 8.4 |
| Vector only | 0.741 | 0.788 | 0.607 | 13.2 |
| Hybrid (RRF) | 0.752 | 0.818 | 0.656 | 18.7 |

*SciFact (BEIR), 5,183 docs, 300 queries · all-MiniLM-L6-v2 · Apple Silicon GPU (MPS) · index build 15.2s*

Three things stood out:

- **Hybrid wins on every quality metric.** Recall@10 rises from 0.788 (vector only) to 0.818: three more correct documents per 100 queries, with no extra model or fine-tuning.
- **BM25 is surprisingly strong here.** Scientific text is full of precise terms (gene names, drug names) that keyword search matches exactly, which is why it beats vector search on MRR@10 (0.619 vs 0.607).
- **The cost is small.** Hybrid adds about 5 ms per query, because it runs both searches. For a RAG pipeline where the LLM call takes seconds, that's negligible.


## Key takeaways

- Vector search understands **meaning** but misses **exact terms**; BM25 is the opposite.
- **Hybrid search** runs both and merges the results.
- **Reciprocal Rank Fusion** merges rankings without worrying about score scales — `k = 60` is a solid default.
- For production, add a **reranker** and **measure recall** on real queries.

If you're building a RAG system and your retriever "almost" works, hybrid search is usually the cheapest win available. Try it on your own data and see how many previously missed queries suddenly land.
