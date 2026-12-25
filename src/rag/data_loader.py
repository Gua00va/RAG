"""Data loader for the Open RAG Bench (arXiv) dataset.

Dataset layout (BEIR-like), under DATA_DIR:
    corpus/{paper_id}.json  - one pre-parsed paper per file (no PDF parsing needed)
    queries.json            - {query_id: {query, type, source}}
    answers.json            - {query_id: reference answer}
    qrels.json              - {query_id: {doc_id, section_id}}  (one relevant section per query)

Design notes:
- The corpus is large (~700MB, mostly base64 images), so `load_corpus` is a lazy
  generator: one paper in memory at a time.
- Images are dropped by default; text embedding models cannot use them.
- Ground truth is *section-level*, so every Section keeps (doc_id, section_id).
  Whatever chunking you do later must preserve that pair for evaluation.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from rag import config


@dataclass
class Section:
    doc_id: str
    section_id: int
    text: str
    tables: dict[str, str] = field(default_factory=dict)  # table_id -> markdown
    images: dict[str, str] = field(default_factory=dict)  # image_id -> base64 (empty unless requested)


@dataclass
class Document:
    id: str
    title: str
    abstract: str
    authors: list[str]
    categories: list[str]
    sections: list[Section]


@dataclass
class Query:
    id: str
    text: str
    type: str  # "abstractive" | "extractive"
    source: str  # "text" | "text-image" | "text-table" | "text-table-image"


@dataclass
class Qrel:
    query_id: str
    doc_id: str
    section_id: int


@dataclass
class EvalExample:
    query: Query
    answer: str
    qrel: Qrel


def _read_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def parse_document(raw: dict, include_images: bool = False) -> Document:
    doc_id = raw["id"]
    sections = [
        Section(
            doc_id=doc_id,
            section_id=s["section_id"],
            text=s.get("text", ""),
            tables=s.get("tables") or {},
            images=(s.get("images") or {}) if include_images else {},
        )
        for s in raw.get("sections", [])
    ]
    return Document(
        id=doc_id,
        title=raw.get("title", ""),
        abstract=raw.get("abstract", ""),
        authors=raw.get("authors", []),
        categories=raw.get("categories", []),
        sections=sections,
    )


def load_corpus(data_dir: Path | None = None, include_images: bool = False) -> Iterator[Document]:
    """Lazily yield every Document in corpus/, in sorted filename order."""
    corpus_dir = Path(data_dir or config.DATA_DIR) / "corpus"
    for path in sorted(corpus_dir.glob("*.json")):
        yield parse_document(_read_json(path), include_images=include_images)


def load_queries(data_dir: Path | None = None) -> dict[str, Query]:
    raw = _read_json(Path(data_dir or config.DATA_DIR) / "queries.json")
    return {
        qid: Query(id=qid, text=q["query"], type=q["type"], source=q["source"])
        for qid, q in raw.items()
    }


def load_answers(data_dir: Path | None = None) -> dict[str, str]:
    return _read_json(Path(data_dir or config.DATA_DIR) / "answers.json")


def load_qrels(data_dir: Path | None = None) -> dict[str, Qrel]:
    raw = _read_json(Path(data_dir or config.DATA_DIR) / "qrels.json")
    return {
        qid: Qrel(query_id=qid, doc_id=r["doc_id"], section_id=int(r["section_id"]))
        for qid, r in raw.items()
    }


def load_eval_set(data_dir: Path | None = None) -> list[EvalExample]:
    """Join queries, answers and qrels on query id."""
    queries = load_queries(data_dir)
    answers = load_answers(data_dir)
    qrels = load_qrels(data_dir)
    return [EvalExample(query=q, answer=answers[qid], qrel=qrels[qid]) for qid, q in queries.items()]


def find_dangling_qrels(qrels: dict[str, Qrel], data_dir: Path | None = None) -> list[Qrel]:
    """Return qrels whose (doc_id, section_id) does not exist in the corpus."""
    existing = {(s.doc_id, s.section_id) for d in load_corpus(data_dir) for s in d.sections}
    return [r for r in qrels.values() if (r.doc_id, r.section_id) not in existing]


def corpus_stats(data_dir: Path | None = None) -> dict[str, float]:
    """Counts and section-length stats; useful when deciding on a chunking strategy."""
    n_docs = n_sections = total_chars = max_chars = 0
    for doc in load_corpus(data_dir):
        n_docs += 1
        for s in doc.sections:
            n_sections += 1
            n = len(s.text)
            total_chars += n
            max_chars = max(max_chars, n)
    return {
        "docs": n_docs,
        "sections": n_sections,
        "avg_section_chars": total_chars / max(n_sections, 1),
        "max_section_chars": max_chars,
    }
