"""Inference/eval pipeline: for each query -> retrieve -> (generate) -> evaluate vs qrels.

TODO(you): wire the modules together.
"""

from rag.data_loader import load_eval_set  # noqa: F401
from rag.evaluator import evaluate  # noqa: F401
from rag.retriever import Retriever  # noqa: F401


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
