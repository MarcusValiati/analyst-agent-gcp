"""Builds the RAG vector index from docs/policies/*.md.

Usage (from the project root):  python scripts/build_index.py
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / "analyst" / ".env")  # must run before importing the package

from analyst import config, rag  # noqa: E402

if __name__ == "__main__":
    print(f"Embedding with {config.EMBEDDING_MODEL}...")
    n = rag.build_index(ROOT / "docs" / "policies")
    print(f"Done: {n} chunks saved to {config.INDEX_PATH.relative_to(ROOT)}")

    print("\nQuick search test:")
    for hit in rag.search("How many days do I have to return clothes I didn't like?", k=3):
        print(f"  {hit['similarity']:.3f}  {hit['source']} › {hit['section']}")
