"""Generation: answer a question from retrieved context with an LLM.

Concepts: build a prompt with the retrieved chunks as context, instruct the model to
answer only from them (and say when the context is insufficient), then call the LLM.
Optional until retrieval quality is measured. Compare outputs with answers.json
(the reference answers) manually or with an LLM judge.
"""

from __future__ import annotations

from rag.vector_store import SearchResult


def build_prompt(question: str, contexts: list[SearchResult]) -> str:
    """TODO(you): prompt template."""
    raise NotImplementedError


def generate_answer(question: str, contexts: list[SearchResult]) -> str:
    """TODO(you): call an LLM and return the answer text."""
    raise NotImplementedError
