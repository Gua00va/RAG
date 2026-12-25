"""Retriever: query text -> ranked chunks.

Glue between Embedder and VectorStore: embed the query (input_type="query"), search top-k.
Extensions to try later: hybrid (BM25 + vector), reranking, dedup chunks from the same
section, query rewriting.
"""

from __future__ import annotations

from rag import config
from rag.embedder import VoyageEmbedder
from rag.vector_store import PgVectorStore, SearchResult


class Retriever:
    def __init__(self, embedder: VoyageEmbedder, store: PgVectorStore):
        self.embedder = embedder
        self.store = store

    def retrieve(self, query: str, k: int = config.TOP_K) -> list[SearchResult]:
        """TODO(you)."""
        raise NotImplementedError
