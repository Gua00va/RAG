"""Central settings. Values come from environment variables (.env), with defaults."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("RAG_DATA_DIR", "~/open_ragbench/pdf/arxiv")).expanduser()
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://localhost:5433/ragbench")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "voyage-3.5")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
TOP_K = int(os.getenv("TOP_K", "5"))
