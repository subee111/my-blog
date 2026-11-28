"""TODO 2: benchmark BM25 vs dense vs hybrid (RRF) retrieval on BEIR SciFact.

SciFact: ~5.2k scientific abstracts, 300 test queries with human relevance labels.
Prints a Markdown table ready to paste into the blog post.
"""
from __future__ import annotations

import platform
import time
from collections import defaultdict
from typing import Callable

import torch
from datasets import load_dataset

from hybrid_retriever import HybridRetriever

K_VALUES = (5, 10)
CANDIDATES = 50  # per-retriever pool before RRF fusion


def load_scifact():
    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    queries = load_dataset("BeIR/scifact", "queries", split="queries")
    qrels = load_dataset("BeIR/scifact-qrels", split="test")

    doc_ids = [str(row["_id"]) for row in corpus]
    docs = [f"{row['title']}. {row['text']}" for row in corpus]

    relevant: dict[str, set[str]] = defaultdict(set)
    for row in qrels:
        if row["score"] > 0:
            relevant[str(row["query-id"])].add(str(row["corpus-id"]))

    query_text = {str(row["_id"]): row["text"] for row in queries}
    test_queries = [(qid, query_text[qid]) for qid in relevant if qid in query_text]
    return doc_ids, docs, test_queries, relevant


def evaluate(
    rank_fn: Callable[[str], list[int]],
    doc_ids: list[str],
    test_queries: list[tuple[str, str]],
    relevant: dict[str, set[str]],
) -> dict[str, float]:
    recalls = {k: 0.0 for k in K_VALUES}
    mrr = 0.0
    start = time.perf_counter()
    for qid, text in test_queries:
        ranked = [doc_ids[i] for i in rank_fn(text)]
        gold = relevant[qid]
        for k in K_VALUES:
            recalls[k] += len(set(ranked[:k]) & gold) / len(gold)
        for pos, doc in enumerate(ranked[:10], start=1):
            if doc in gold:
                mrr += 1.0 / pos
                break
    elapsed_ms = (time.perf_counter() - start) * 1000
    n = len(test_queries)
    result = {f"Recall@{k}": recalls[k] / n for k in K_VALUES}
    result["MRR@10"] = mrr / n
    result["ms/query"] = elapsed_ms / n
    return result


def hardware() -> str:
    if torch.cuda.is_available():
        return f"NVIDIA {torch.cuda.get_device_name(0)} (CUDA)"
    if torch.backends.mps.is_available():
        return f"Apple Silicon GPU (MPS), {platform.machine()}"
    return f"CPU only ({platform.processor() or platform.machine()})"


def main() -> None:
    print("Loading SciFact...")
    doc_ids, docs, test_queries, relevant = load_scifact()
    print(f"{len(docs)} documents, {len(test_queries)} test queries")

    print("Building indexes (BM25 + embeddings)...")
    t0 = time.perf_counter()
    retriever = HybridRetriever(docs)
    index_s = time.perf_counter() - t0

    methods = {
        "BM25 only": lambda q: retriever._bm25_ranking(q, 10),
        "Vector only": lambda q: retriever._dense_ranking(q, 10),
        "Hybrid (RRF)": lambda q: [
            r.doc_id for r in retriever.search(q, top_k=10, candidates=CANDIDATES)
        ],
    }

    rows = {}
    for name, fn in methods.items():
        print(f"Evaluating {name}...")
        rows[name] = evaluate(fn, doc_ids, test_queries, relevant)

    cols = [f"Recall@{k}" for k in K_VALUES] + ["MRR@10", "ms/query"]
    print("\n--- Paste below into the blog post ---\n")
    print("| Method | " + " | ".join(cols) + " |")
    print("| --- | " + " | ".join("---" for _ in cols) + " |")
    for name, res in rows.items():
        cells = [f"{res[c]:.3f}" if c != "ms/query" else f"{res[c]:.1f}" for c in cols]
        print(f"| {name} | " + " | ".join(cells) + " |")
    print(
        f"\n*SciFact (BEIR), {len(docs):,} docs, {len(test_queries)} queries · "
        f"all-MiniLM-L6-v2 · {hardware()} · index build {index_s:.1f}s*"
    )


if __name__ == "__main__":
    main()
