"""Ingestion pipeline: load corpus -> chunk -> embed -> store.

Each chunking variant goes into its own table (chunks_<variant>) so variants can be compared.
Re-runs resume: chunks already in the table are skipped.

    uv run python scripts/ingest.py --variant hybrid --limit 20 --dry-run   # no API/DB
    uv run python scripts/ingest.py --variant hybrid --limit 20             # small real run
    uv run python scripts/ingest.py --variant hybrid                        # full corpus
"""

import argparse
import itertools
import statistics

from tqdm import tqdm

from rag.chunker import PRESETS, Chunk, chunk_document
from rag.data_loader import load_corpus
from rag.embedder import VoyageEmbedder
from rag.vector_store import PgVectorStore


def table_for(variant: str) -> str:
    return "chunks_" + variant.replace("+", "_")


def print_stats(chunks: list[Chunk]) -> None:
    lens = sorted(len(c.text) for c in chunks)
    kinds: dict[str, int] = {}
    for c in chunks:
        kinds[c.metadata.get("kind", "?")] = kinds.get(c.metadata.get("kind", "?"), 0) + 1
    print(f"chunks={len(lens)} kinds={kinds}")
    print(
        f"chars min={lens[0]} median={int(statistics.median(lens))} "
        f"p90={lens[int(len(lens) * 0.9)]} max={lens[-1]}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=sorted(PRESETS), default="hybrid")
    ap.add_argument("--limit", type=int, default=None, help="only the first N papers")
    ap.add_argument("--batch-size", type=int, default=256, help="chunks embedded + stored per step")
    ap.add_argument("--dry-run", action="store_true", help="chunk and print stats only; no API or DB calls")
    args = ap.parse_args()

    cfg = PRESETS[args.variant]
    docs = itertools.islice(load_corpus(), args.limit)

    if args.dry_run:
        chunks = [c for doc in tqdm(docs, desc="chunking") for c in chunk_document(doc, cfg)]
        print(f"variant={cfg.name} (dry run)")
        print_stats(chunks)
        return

    store = PgVectorStore(table=table_for(args.variant))
    store.init_schema()
    done = store.existing_ids()
    embedder = VoyageEmbedder()
    print(f"variant={cfg.name} table={store.table} already stored={len(done)}")

    buffer: list[Chunk] = []
    stored = skipped = 0

    def flush() -> None:
        nonlocal stored
        if buffer:
            store.upsert(buffer, embedder.embed_documents([c.text for c in buffer]))
            stored += len(buffer)
            buffer.clear()

    for doc in tqdm(docs, desc="ingesting", total=args.limit or 1000):
        for chunk in chunk_document(doc, cfg):
            if chunk.chunk_id in done:
                skipped += 1
                continue
            buffer.append(chunk)
            if len(buffer) >= args.batch_size:
                flush()
    flush()
    print(f"stored={stored} skipped={skipped} total_in_table={store.count()}")


if __name__ == "__main__":
    main()
