from types import SimpleNamespace

import pytest
import voyageai.error as verr

from rag.chunker import HYBRID, SECTION, Document, chunk_document
from rag.data_loader import Section
from rag.embedder import VoyageEmbedder, make_batches
from rag.vector_store import PgVectorStore


class FakeClient:
    def __init__(self, fail_times=0):
        self.calls = []
        self.fail_times = fail_times

    def embed(self, texts, model, input_type, output_dimension):
        self.calls.append((list(texts), input_type))
        if self.fail_times:
            self.fail_times -= 1
            raise verr.RateLimitError("slow down")
        return SimpleNamespace(embeddings=[[float(len(t))] for t in texts])


def test_make_batches_respects_limits_and_order():
    texts = [str(i) * 10 for i in range(10)]
    batches = list(make_batches(texts, max_texts=4, max_chars=1000))
    assert [len(b) for b in batches] == [4, 4, 2]
    assert [t for b in batches for t in b] == texts
    by_chars = list(make_batches(texts, max_texts=100, max_chars=25))
    assert all(sum(map(len, b)) <= 25 for b in by_chars)


def test_embed_documents_uses_document_input_type_and_keeps_order():
    client = FakeClient()
    out = VoyageEmbedder(client=client).embed_documents(["a", "bb", "ccc"])
    assert out == [[1.0], [2.0], [3.0]]
    assert {c[1] for c in client.calls} == {"document"}


def test_embed_query_uses_query_input_type():
    client = FakeClient()
    assert VoyageEmbedder(client=client).embed_query("hello") == [5.0]
    assert client.calls[0][1] == "query"


def test_retries_on_rate_limit_then_succeeds():
    client = FakeClient(fail_times=2)
    emb = VoyageEmbedder(client=client, base_delay=0)
    assert emb.embed_documents(["x"]) == [[1.0]]
    assert len(client.calls) == 3


def test_gives_up_after_max_retries():
    emb = VoyageEmbedder(client=FakeClient(fail_times=99), max_retries=2, base_delay=0)
    with pytest.raises(verr.RateLimitError):
        emb.embed_documents(["x"])


def test_auth_error_is_not_retried():
    class Bad(FakeClient):
        def embed(self, *a, **k):
            self.calls.append(1)
            raise verr.AuthenticationError("bad key")

    client = Bad()
    with pytest.raises(verr.AuthenticationError):
        VoyageEmbedder(client=client, base_delay=0).embed_documents(["x"])
    assert len(client.calls) == 1


@pytest.mark.parametrize("bad", ["chunks; DROP TABLE x", "Chunks", "a-b", ""])
def test_store_rejects_unsafe_table_names(bad):
    with pytest.raises(ValueError):
        PgVectorStore(table=bad)


def test_store_accepts_variant_table_name():
    assert PgVectorStore(table="chunks_section_ctx").table == "chunks_section_ctx"


def _doc(text, tables=None):
    return Document("p1", "A Title", "", [], [], [Section("p1", 3, text, tables or {})])


def test_chunks_keep_ids_and_are_deterministic():
    doc = _doc("# H\n\nbody")
    a, b = chunk_document(doc, HYBRID), chunk_document(doc, HYBRID)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b] == ["p1:3:0"]
    assert (a[0].doc_id, a[0].section_id) == ("p1", 3)
    assert a[0].text.startswith("Title: A Title")


def test_long_section_splits_only_under_hybrid():
    text = "# H\n\n" + "\n\n".join("word " * 200 for _ in range(30))
    assert len(chunk_document(_doc(text), SECTION)) == 1
    pieces = chunk_document(_doc(text), HYBRID)
    assert len(pieces) > 1
    assert all(p.text.count("# H") >= 1 for p in pieces)
    assert len({p.chunk_id for p in pieces}) == len(pieces)


def test_small_table_inlined_and_empty_section_skipped():
    assert "| a |" in chunk_document(_doc("# H\n\nx", {"t0": "| a |"}), HYBRID)[0].text
    assert chunk_document(_doc("   "), HYBRID) == []
