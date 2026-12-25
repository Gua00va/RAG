"""Retrieval evaluation against qrels.

Each query has exactly ONE relevant section: qrel = (doc_id, section_id). A retrieved
chunk is a hit if its (doc_id, section_id) equals the qrel (so chunking must preserve it).

Metrics:
- hit@k / recall@k: fraction of queries whose relevant section is in the top-k.
- MRR: mean of 1/rank of the relevant section (0 if absent) - rewards ranking it higher.
Also worth slicing by query type (abstractive/extractive) and source (text/table/image).
"""

from __future__ import annotations

from rag.data_loader import EvalExample
from rag.vector_store import SearchResult


def is_hit(result: SearchResult, example: EvalExample) -> bool:
    """TODO(you): compare (doc_id, section_id) of the result with the qrel."""
    raise NotImplementedError


def evaluate(examples: list[EvalExample], retrieved: dict[str, list[SearchResult]], ks=(1, 3, 5, 10)) -> dict:
    """TODO(you): compute hit@k for each k and MRR. `retrieved` is keyed by query id."""
    raise NotImplementedError
