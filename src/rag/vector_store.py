"""pgvector-backed store (PostgreSQL 14 on port 5433).

Concepts:
- pgvector adds a `vector(N)` column type and distance operators:
  `<=>` cosine distance, `<->` L2, `<#>` negative inner product.
- Without an index, search is exact but scans every row. HNSW / IVFFlat give approximate
  nearest-neighbour search: faster, slightly lossy. Pick an index that matches the
  operator class you query with (e.g. vector_cosine_ops for `<=>`).
- Ingestion should be idempotent (upsert on chunk_id) so a crashed run can resume.

Schema: <table>(chunk_id PK, doc_id, section_id, text, metadata jsonb, embedding vector(DIM)).
One table per chunking variant lets variants be compared side by side.
Requires `CREATE EXTENSION vector;` in the target database (needs sufficient privileges).
Score returned by search is cosine similarity (1 - cosine distance): higher is better.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.types.json import Jsonb

from rag import config
from rag.chunker import Chunk

_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity (1 - cosine distance); higher = more similar


class PgVectorStore:
    def __init__(
        self,
        dsn: str = config.DATABASE_URL,
        dim: int = config.EMBEDDING_DIM,
        table: str = "chunks",
    ):
        if not _IDENT.match(table):
            raise ValueError(f"invalid table name {table!r}: use lowercase letters, digits, underscores")
        self.dsn = dsn
        self.dim = dim
        self.table = table
        self._t = sql.Identifier(table)

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self.dsn)
        register_vector(conn)
        return conn

    def init_schema(self) -> None:
        """CREATE EXTENSION, table, and HNSW cosine index (all idempotent)."""
        with psycopg.connect(self.dsn, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        with self._connect() as conn:
            conn.execute(
                sql.SQL(
                    "CREATE TABLE IF NOT EXISTS {t} ("
                    "chunk_id text PRIMARY KEY, doc_id text NOT NULL, section_id integer NOT NULL, "
                    "text text NOT NULL, metadata jsonb NOT NULL DEFAULT '{{}}', "
                    "embedding vector({dim}) NOT NULL)"
                ).format(t=self._t, dim=sql.Literal(self.dim))
            )
            conn.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {idx} ON {t} USING hnsw (embedding vector_cosine_ops)").format(
                    idx=sql.Identifier(f"{self.table}_embedding_idx"), t=self._t
                )
            )
            conn.execute(
                sql.SQL("CREATE INDEX IF NOT EXISTS {idx} ON {t} (doc_id, section_id)").format(
                    idx=sql.Identifier(f"{self.table}_section_idx"), t=self._t
                )
            )

    def existing_ids(self) -> set[str]:
        """chunk_ids already stored; lets ingestion skip them and resume after a crash."""
        with self._connect() as conn:
            return {r[0] for r in conn.execute(sql.SQL("SELECT chunk_id FROM {t}").format(t=self._t))}

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute(sql.SQL("SELECT count(*) FROM {t}").format(t=self._t)).fetchone()[0]

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Insert or update rows (one transaction per call)."""
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        if not chunks:
            return
        query = sql.SQL(
            "INSERT INTO {t} (chunk_id, doc_id, section_id, text, metadata, embedding) "
            "VALUES (%s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (chunk_id) DO UPDATE SET doc_id = EXCLUDED.doc_id, "
            "section_id = EXCLUDED.section_id, text = EXCLUDED.text, "
            "metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding"
        ).format(t=self._t)
        rows = [
            (c.chunk_id, c.doc_id, c.section_id, c.text, Jsonb(c.metadata), Vector(e))
            for c, e in zip(chunks, embeddings)
        ]
        with self._connect() as conn, conn.cursor() as cur:
            cur.executemany(query, rows)

    def search(self, query_embedding: list[float], k: int = config.TOP_K) -> list[SearchResult]:
        """Top-k nearest chunks by cosine distance, most similar first."""
        query = sql.SQL(
            "SELECT chunk_id, doc_id, section_id, text, metadata, 1 - (embedding <=> %s) AS score "
            "FROM {t} ORDER BY embedding <=> %s LIMIT %s"
        ).format(t=self._t)
        qv = Vector(query_embedding)
        with self._connect() as conn:
            rows = conn.execute(query, (qv, qv, k)).fetchall()
        return [
            SearchResult(Chunk(chunk_id=r[0], doc_id=r[1], section_id=r[2], text=r[3], metadata=r[4]), float(r[5]))
            for r in rows
        ]
