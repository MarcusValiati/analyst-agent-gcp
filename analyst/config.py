"""Central agent settings (read from environment variables / .env)."""

import os
from pathlib import Path

# GCP project used for BigQuery queries (and for Gemini when billing is enabled).
PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", "")
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")

# Models (change them here or in .env when Google releases new versions).
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))

# Public dataset the agent queries.
DATASET = "bigquery-public-data.thelook_ecommerce"

# Safety limits for LLM-generated SQL.
MAX_BYTES_BILLED = int(os.getenv("MAX_BYTES_BILLED", str(2 * 1024**3)))  # 2 GB per query
MAX_ROWS = int(os.getenv("MAX_ROWS", "50"))

# Where the RAG vector index lives (built by scripts/build_index.py).
INDEX_PATH = Path(__file__).parent / "rag_index" / "index.json"
