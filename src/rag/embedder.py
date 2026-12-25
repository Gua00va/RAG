"""Embeddings via Voyage AI.

Concepts:
- An embedding model maps text -> a fixed-size vector; similar meaning -> nearby vectors.
- Voyage is asymmetric: use input_type="document" for corpus chunks and
  input_type="query" for questions. Mixing them up hurts retrieval.
- The API limits texts per request and tokens per request, and rate-limits you, so
  embedding ~19k+ chunks needs batching, retries/backoff and (ideally) progress + resume.
- Vector size must match the pgvector column dimension (config.EMBEDDING_DIM).

Needs VOYAGE_API_KEY in .env.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

import voyageai
import voyageai.error as verr

from rag import config

# Errors worth retrying; auth / invalid-request errors are not.
_RETRYABLE = (
    verr.RateLimitError,
    verr.ServerError,
    verr.ServiceUnavailableError,
    verr.APIConnectionError,
    verr.Timeout,
    verr.TryAgain,
)

MAX_BATCH_TEXTS = 64
# Keeps a request well under Voyage's per-request token cap (~4 chars per token).
MAX_BATCH_CHARS = 200_000


def make_batches(
    texts: list[str], max_texts: int = MAX_BATCH_TEXTS, max_chars: int = MAX_BATCH_CHARS
) -> Iterator[list[str]]:
    """Group texts into batches bounded by count and total characters, preserving order."""
    batch: list[str] = []
    chars = 0
    for text in texts:
        if batch and (len(batch) >= max_texts or chars + len(text) > max_chars):
            yield batch
            batch, chars = [], 0
        batch.append(text)
        chars += len(text)
    if batch:
        yield batch


class VoyageEmbedder:
    def __init__(
        self,
        model: str = config.EMBEDDING_MODEL,
        client: voyageai.Client | None = None,
        max_retries: int = 6,
        base_delay: float = 2.0,
    ):
        self.model = model
        self.max_retries = max_retries
        self.base_delay = base_delay
        # max_retries=0: we do our own backoff so retries are visible and bounded.
        self._client = client or voyageai.Client(api_key=config.VOYAGE_API_KEY or None, max_retries=0)

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        for attempt in range(self.max_retries + 1):
            try:
                result = self._client.embed(
                    texts,
                    model=self.model,
                    input_type=input_type,
                    output_dimension=config.EMBEDDING_DIM,
                )
                return result.embeddings
            except _RETRYABLE:
                if attempt == self.max_retries:
                    raise
                time.sleep(self.base_delay * 2**attempt)
        raise AssertionError("unreachable")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed corpus chunks (input_type="document"), batched; output order matches input."""
        out: list[list[float]] = []
        for batch in make_batches(texts):
            out.extend(self._embed(batch, "document"))
        return out

    def embed_query(self, text: str) -> list[float]:
        """Embed one query with input_type="query"."""
        return self._embed([text], "query")[0]
