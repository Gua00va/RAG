import importlib

import pytest


@pytest.mark.parametrize("mod", ["chunker", "embedder", "vector_store", "retriever", "generator", "evaluator"])
def test_imports(mod):
    importlib.import_module(f"rag.{mod}")
