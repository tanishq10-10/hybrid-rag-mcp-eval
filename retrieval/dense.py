"""Variant A (Control): Dense vector retrieval over normalized FAISS IndexFlatIP."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_FAISS_INDEX_PATH = ROOT_DIR / "artifacts" / "faiss.index"
DEFAULT_CORPUS_PATH = ROOT_DIR / "data" / "corpus_docs.jsonl"
DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"

_RETRIEVER_CACHE: dict[tuple[str, str, str, str], "DenseRetriever"] = {}


def get_compute_device() -> str:
    """Return 'cuda' when a CUDA GPU is available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_sentence_transformer(
    model_name: str = DEFAULT_MODEL_NAME,
    device: str | None = None,
) -> SentenceTransformer:
    """Load SentenceTransformer offline from local cache first, falling back if uncached."""
    resolved_device = device or get_compute_device()
    try:
        return SentenceTransformer(
            model_name,
            device=resolved_device,
            local_files_only=True,
        )
    except Exception:
        return SentenceTransformer(model_name, device=resolved_device)


def load_corpus_documents(
    corpus_path: Path | str = DEFAULT_CORPUS_PATH,
) -> list[dict[str, Any]]:
    """Load JSONL corpus documents in index order."""
    path = Path(corpus_path)
    if not path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")
    docs: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                docs.append(json.loads(stripped))
    return docs


class DenseRetriever:
    """Dense embedding retriever backed by normalized FAISS IndexFlatIP."""

    def __init__(
        self,
        index_path: Path | str = DEFAULT_FAISS_INDEX_PATH,
        corpus_path: Path | str = DEFAULT_CORPUS_PATH,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
        model: SentenceTransformer | None = None,
    ) -> None:
        self.index_path = Path(index_path)
        self.corpus_path = Path(corpus_path)
        self.model_name = model_name
        self.device = device or get_compute_device()

        if not self.index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {self.index_path}")

        self.docs = load_corpus_documents(self.corpus_path)
        self.docs_by_id = {doc["doc_id"]: doc for doc in self.docs}
        self.index = faiss.read_index(str(self.index_path))

        if self.index.ntotal != len(self.docs):
            raise ValueError(
                f"FAISS index vector count ({self.index.ntotal}) does not match "
                f"corpus document count ({len(self.docs)})."
            )

        self.model = (
            model
            if model is not None
            else load_sentence_transformer(model_name=self.model_name, device=self.device)
        )

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a query string into an L2-normalized float32 vector."""
        embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vector = np.asarray(embedding, dtype=np.float32)
        if vector.ndim == 1:
            vector = vector.reshape(1, -1)
        faiss.normalize_L2(vector)
        return vector

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float, str]]:
        """Return top-k (doc_id, score, text) tuples ordered by cosine similarity."""
        if top_k <= 0 or not query or not query.strip() or self.index.ntotal == 0:
            return []

        k = min(int(top_k), self.index.ntotal)
        query_vec = self.encode_query(query)
        scores, indices = self.index.search(query_vec, k)

        results: list[tuple[str, float, str]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.docs):
                continue
            doc = self.docs[int(idx)]
            results.append((doc["doc_id"], float(score), doc["text"]))

        results.sort(key=lambda item: (-item[1], item[0]))
        return results


def get_dense_retriever(
    index_path: Path | str = DEFAULT_FAISS_INDEX_PATH,
    corpus_path: Path | str = DEFAULT_CORPUS_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    device: str | None = None,
) -> DenseRetriever:
    """Return a cached DenseRetriever instance for the requested paths/model."""
    resolved_device = device or get_compute_device()
    cache_key = (
        str(Path(index_path).resolve()),
        str(Path(corpus_path).resolve()),
        model_name,
        resolved_device,
    )
    if cache_key not in _RETRIEVER_CACHE:
        _RETRIEVER_CACHE[cache_key] = DenseRetriever(
            index_path=index_path,
            corpus_path=corpus_path,
            model_name=model_name,
            device=resolved_device,
        )
    return _RETRIEVER_CACHE[cache_key]


def retrieve_dense(
    query: str,
    top_k: int = 5,
    index_path: Path | str = DEFAULT_FAISS_INDEX_PATH,
    corpus_path: Path | str = DEFAULT_CORPUS_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    device: str | None = None,
) -> list[tuple[str, float, str]]:
    """Convenience function for Variant A dense vector retrieval."""
    retriever = get_dense_retriever(
        index_path=index_path,
        corpus_path=corpus_path,
        model_name=model_name,
        device=device,
    )
    return retriever.search(query=query, top_k=top_k)
