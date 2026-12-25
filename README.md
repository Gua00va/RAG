# rag

Learning project: RAG over the Open RAG Bench (arXiv) dataset (`vectara/open_ragbench`).

## Pipeline
corpus JSON -> `data_loader` -> `chunker` -> `embedder` (Voyage) -> `vector_store` (pgvector)
queries.json -> `retriever` -> (`generator`) -> `evaluator` (vs qrels.json)

## Data
Expected at `~/open_ragbench/pdf/arxiv` (override with `RAG_DATA_DIR`). The corpus is already
parsed JSON: 1000 papers, 18,840 sections. Ground truth (qrels) is one `(doc_id, section_id)` per query.

## Setup
    uv sync
    cp .env.example .env   # fill in VOYAGE_API_KEY and DATABASE_URL (Postgres port 5433)
    uv run pytest

## Status
Implemented: `config`, `data_loader`. Everything else is a stub with `TODO(you)`.
