import pytest

from rag import config
from rag.data_loader import (
    corpus_stats,
    find_dangling_qrels,
    load_corpus,
    load_eval_set,
    load_qrels,
    load_queries,
)

pytestmark = pytest.mark.skipif(not config.DATA_DIR.exists(), reason="dataset not downloaded")


def test_queries_answers_qrels_align():
    examples = load_eval_set()
    assert len(examples) == 3045
    assert all(e.query.id == e.qrel.query_id for e in examples)


def test_corpus_loads_without_images_by_default():
    doc = next(load_corpus())
    assert doc.sections
    assert all(not s.images for s in doc.sections)


def test_images_included_on_request():
    assert any(s.images for d in load_corpus(include_images=True) for s in d.sections)


def test_all_qrels_resolve_to_sections():
    assert find_dangling_qrels(load_qrels()) == []


def test_stats():
    stats = corpus_stats()
    assert stats["docs"] == 1000
    assert len(load_queries()) == 3045
