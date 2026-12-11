"""Variant B (Treatment): Hybrid BM25 + FAISS retrieval via Reciprocal Rank Fusion."""

from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from retrieval.dense import (
    DEFAULT_CORPUS_PATH,
    DEFAULT_FAISS_INDEX_PATH,
    DEFAULT_MODEL_NAME,
    DenseRetriever,
    get_dense_retriever,
)

DEFAULT_BM25_INDEX_PATH = ROOT_DIR / "artifacts" / "bm25_index.pkl"
RRF_K = 60

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[_-][a-z0-9]+)*")
_HYBRID_CACHE: dict[tuple[str, str, str, str, str, int], "HybridRRFRetriever"] = {}


def tokenize_text(text: str) -> list[str]:
    """Tokenize technical text for BM25 while preserving compound identifiers and parts."""
    if not text:
        return []
    tokens: list[str] = []
    for match in _TOKEN_PATTERN.findall(text.lower()):
        tokens.append(match)
        if "_" in match or "-" in match:
            for subtoken in re.split(r"[_-]+", match):
                if subtoken and subtoken != match:
                    tokens.append(subtoken)
    return tokens


def reciprocal_rank_fusion(
    dense_doc_ids: Sequence[str],
    bm25_doc_ids: Sequence[str],
    k: int = RRF_K,
) -> list[tuple[str, float]]:
    """Fuse dense and BM25 rankings using 1 / (k + rank_dense) + 1 / (k + rank_bm25)."""
    if k < 0:
        raise ValueError("RRF constant k must be non-negative.")

    scores: dict[str, float] = {}

    seen_dense: set[str] = set()
    dense_rank = 0
    for doc_id in dense_doc_ids:
        if doc_id in seen_dense:
            continue
        seen_dense.add(doc_id)
        dense_rank += 1
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + dense_rank)

    seen_bm25: set[str] = set()
    bm25_rank = 0
    for doc_id in bm25_doc_ids:
        if doc_id in seen_bm25:
            continue
        seen_bm25.add(doc_id)
        bm25_rank += 1
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + bm25_rank)

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRRFRetriever:
    """Hybrid retriever combining BM25 lexical ranks and FAISS dense ranks with RRF."""

    def __init__(
        self,
        bm25_path: Path | str = DEFAULT_BM25_INDEX_PATH,
        index_path: Path | str = DEFAULT_FAISS_INDEX_PATH,
        corpus_path: Path | str = DEFAULT_CORPUS_PATH,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
        rrf_k: int = RRF_K,
        dense_retriever: DenseRetriever | None = None,
    ) -> None:
        self.bm25_path = Path(bm25_path)
        self.rrf_k = int(rrf_k)

        if not self.bm25_path.exists():
            raise FileNotFoundError(f"BM25 index not found: {self.bm25_path}")

        with self.bm25_path.open("rb") as handle:
            payload = pickle.load(handle)

        self.bm25 = payload["bm25"]
        self.bm25_doc_ids: list[str] = list(payload["doc_ids"])

        self.dense_retriever = (
            dense_retriever
            if dense_retriever is not None
            else get_dense_retriever(
                index_path=index_path,
                corpus_path=corpus_path,
                model_name=model_name,
                device=device,
            )
        )
        self.docs_by_id = self.dense_retriever.docs_by_id

        if len(self.bm25_doc_ids) != len(self.dense_retriever.docs):
            raise ValueError(
                f"BM25 index document count ({len(self.bm25_doc_ids)}) does not match "
                f"dense corpus count ({len(self.dense_retriever.docs)})."
            )

    def search_bm25(self, query: str, top_k: int = 30) -> list[tuple[str, float, str]]:
        """Return top-k (doc_id, bm25_score, text) tuples with positive lexical overlap."""
        if top_k <= 0 or not query or not query.strip():
            return []

        query_tokens = tokenize_text(query)
        if not query_tokens:
            return []

        raw_scores = self.bm25.get_scores(query_tokens)
        scored_docs: list[tuple[str, float]] = [
            (doc_id, float(score))
            for doc_id, score in zip(self.bm25_doc_ids, raw_scores)
            if float(score) > 0.0
        ]
        scored_docs.sort(key=lambda item: (-item[1], item[0]))

        return [
            (doc_id, score, self.docs_by_id[doc_id]["text"])
            for doc_id, score in scored_docs[: int(top_k)]
        ]

    def search_detailed(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return detailed RRF search results with per-retriever ranks and metadata."""
        if top_k <= 0 or not query or not query.strip():
            return []

        total_docs = len(self.bm25_doc_ids)
        pool_k = (
            min(int(candidate_k), total_docs)
            if candidate_k is not None
            else min(total_docs, max(int(top_k) * 5, 30))
        )

        dense_results = self.dense_retriever.search(query, top_k=pool_k)
        bm25_results = self.search_bm25(query, top_k=pool_k)

        dense_info = {
            doc_id: (rank, score)
            for rank, (doc_id, score, _) in enumerate(dense_results, start=1)
        }
        bm25_info = {
            doc_id: (rank, score)
            for rank, (doc_id, score, _) in enumerate(bm25_results, start=1)
        }

        fused = reciprocal_rank_fusion(
            [item[0] for item in dense_results],
            [item[0] for item in bm25_results],
            k=self.rrf_k,
        )

        detailed_results: list[dict[str, Any]] = []
        for doc_id, rrf_score in fused[: int(top_k)]:
            doc = self.docs_by_id[doc_id]
            d_rank, d_score = dense_info.get(doc_id, (None, None))
            b_rank, b_score = bm25_info.get(doc_id, (None, None))
            detailed_results.append(
                {
                    "doc_id": doc_id,
                    "title": doc["title"],
                    "category": doc["category"],
                    "rrf_score": float(rrf_score),
                    "dense_rank": d_rank,
                    "dense_score": d_score,
                    "bm25_rank": b_rank,
                    "bm25_score": b_score,
                    "text": doc["text"],
                }
            )
        return detailed_results

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int | None = None,
    ) -> list[tuple[str, float, str]]:
        """Return top-k (doc_id, rrf_score, text) tuples sorted descending by RRF score."""
        detailed = self.search_detailed(query=query, top_k=top_k, candidate_k=candidate_k)
        return [
            (item["doc_id"], item["rrf_score"], item["text"]) for item in detailed
        ]


def get_hybrid_retriever(
    bm25_path: Path | str = DEFAULT_BM25_INDEX_PATH,
    index_path: Path | str = DEFAULT_FAISS_INDEX_PATH,
    corpus_path: Path | str = DEFAULT_CORPUS_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    device: str | None = None,
    rrf_k: int = RRF_K,
) -> HybridRRFRetriever:
    """Return a cached HybridRRFRetriever instance."""
    dense_retriever = get_dense_retriever(
        index_path=index_path,
        corpus_path=corpus_path,
        model_name=model_name,
        device=device,
    )
    cache_key = (
        str(Path(bm25_path).resolve()),
        str(Path(index_path).resolve()),
        str(Path(corpus_path).resolve()),
        model_name,
        dense_retriever.device,
        int(rrf_k),
    )
    if cache_key not in _HYBRID_CACHE:
        _HYBRID_CACHE[cache_key] = HybridRRFRetriever(
            bm25_path=bm25_path,
            index_path=index_path,
            corpus_path=corpus_path,
            model_name=model_name,
            device=dense_retriever.device,
            rrf_k=rrf_k,
            dense_retriever=dense_retriever,
        )
    return _HYBRID_CACHE[cache_key]


def retrieve_hybrid(
    query: str,
    top_k: int = 5,
    bm25_path: Path | str = DEFAULT_BM25_INDEX_PATH,
    index_path: Path | str = DEFAULT_FAISS_INDEX_PATH,
    corpus_path: Path | str = DEFAULT_CORPUS_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    device: str | None = None,
    rrf_k: int = RRF_K,
) -> list[tuple[str, float, str]]:
    """Convenience function for Variant B hybrid BM25 + FAISS RRF retrieval."""
    retriever = get_hybrid_retriever(
        bm25_path=bm25_path,
        index_path=index_path,
        corpus_path=corpus_path,
        model_name=model_name,
        device=device,
        rrf_k=rrf_k,
    )
    return retriever.search(query=query, top_k=top_k)
