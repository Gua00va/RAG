"""Chunking: turn Documents/Sections into the units that get embedded and retrieved.

Why it matters: the embedding model sees one chunk as one vector. Too big -> the vector
blurs many topics and may exceed the model's token limit; too small -> loses context.
This is usually the biggest lever on retrieval quality.

Data facts (see data_loader.corpus_stats): 18,840 sections, avg ~4.4k chars, max ~113k chars.
Ground truth is a single (doc_id, section_id), so every Chunk MUST carry both so the
evaluator can map a retrieved chunk back to a section.

Decisions for you:
- One chunk per section vs. split long sections into overlapping windows?
- Prepend paper title / abstract to each chunk for context?
- Include table markdown in the chunk text? (tables are in Section.tables)
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import cache
from typing import Literal

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.data_loader import Document, Section


@dataclass
class Chunk:
    chunk_id: str  # unique, e.g. f"{doc_id}:{section_id}:{n}"
    doc_id: str
    section_id: int
    text: str  # what gets embedded
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkConfig:
    prefix: bool = True
    max_section_chars: int | None = 8000  # None = never split
    chunk_size: int = 4000
    chunk_overlap: int = 400
    tables: Literal["inline", "separate", "drop"] = "inline"
    table_max_chars: int = 4000  # inline tables larger than this become their own chunk

    @property
    def name(self) -> str:
        splits = self.max_section_chars is not None
        if not self.prefix and not splits:
            return "section"
        if self.prefix and not splits:
            return "section+ctx"
        if self.prefix and splits:
            return "hybrid"
        return f"custom(prefix={self.prefix},split={self.max_section_chars})"


SECTION = ChunkConfig(prefix=False, max_section_chars=None)
SECTION_CTX = ChunkConfig(prefix=True, max_section_chars=None)
HYBRID = ChunkConfig(prefix=True, max_section_chars=8000)
PRESETS = {c.name: c for c in (SECTION, SECTION_CTX, HYBRID)}


@cache
def _splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def _prefix(doc: Document, cfg: ChunkConfig) -> str:
    return f"Title: {doc.title}\n\n" if cfg.prefix and doc.title else ""


def _header(section: Section) -> str:
    """First line of the section text if it is a markdown header, else ''."""
    first = section.text.lstrip().split("\n", 1)[0]
    return first if first.startswith("#") else ""


def _body_and_tables(section: Section, cfg: ChunkConfig) -> tuple[str, list[tuple[str, str]]]:
    """Section text with small tables appended, plus (table_id, markdown) to emit separately."""
    body = section.text.strip()
    separate: list[tuple[str, str]] = []
    if cfg.tables == "drop":
        return body, separate
    for table_id, md in section.tables.items():
        if not md.strip():
            continue
        if cfg.tables == "inline" and len(md) <= cfg.table_max_chars:
            body += f"\n\nTable {table_id}:\n{md}"
        else:
            separate.append((table_id, md))
    return body, separate


def chunk_section(doc: Document, section: Section, cfg: ChunkConfig = HYBRID) -> list[Chunk]:
    prefix = _prefix(doc, cfg)
    body, separate = _body_and_tables(section, cfg)

    pieces: list[tuple[str, str]] = []  # (kind, text)
    if body:
        if cfg.max_section_chars is not None and len(body) > cfg.max_section_chars:
            header = _header(section)
            for i, piece in enumerate(_splitter(cfg.chunk_size, cfg.chunk_overlap).split_text(body)):
                if i > 0 and header and not piece.startswith(header):
                    piece = f"{header}\n\n{piece}"
                pieces.append(("split", piece))
        else:
            pieces.append(("section", body))
    for table_id, md in separate:
        header = _header(section)
        label = f"{header}\n\n" if header else ""
        pieces.append(("table", f"{label}Table {table_id}:\n{md}"))

    return [
        Chunk(
            chunk_id=f"{doc.id}:{section.section_id}:{n}",
            doc_id=doc.id,
            section_id=section.section_id,
            text=prefix + text,
            metadata={"strategy": cfg.name, "kind": kind, "piece": n},
        )
        for n, (kind, text) in enumerate(pieces)
        if text.strip()
    ]


def chunk_document(doc: Document, cfg: ChunkConfig = HYBRID) -> list[Chunk]:
    return [c for s in doc.sections for c in chunk_section(doc, s, cfg)]


def chunk_corpus(docs: Iterable[Document], cfg: ChunkConfig = HYBRID) -> Iterator[Chunk]:
    for doc in docs:
        yield from chunk_document(doc, cfg)
