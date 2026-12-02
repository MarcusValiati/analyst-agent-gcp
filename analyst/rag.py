"""Simple RAG: document chunking, Gemini embeddings and similarity search."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types

from . import config


# ---------------------------------------------------------------- chunking
def split_into_chunks(text: str, source: str, max_chars: int = 900, overlap: int = 150) -> list[dict]:
    """Splits a markdown document into chunks, following its sections (## ...).

    Each section becomes one chunk; very long sections are split into overlapping
    windows so a rule is never cut in half without context.
    """
    doc_title = ""
    m = re.search(r"^# (.+)$", text, re.MULTILINE)
    if m:
        doc_title = m.group(1).strip()

    sections = re.split(r"(?=^## )", text, flags=re.MULTILINE)
    chunks = []
    for section in sections:
        section = section.strip()
        if not section or section.startswith("# "):
            # text before the first section (title + introduction)
            section = re.sub(r"^# .+$", "", section, flags=re.MULTILINE).strip()
            if not section:
                continue
        section_title = section.splitlines()[0].lstrip("# ").strip() if section.startswith("## ") else "Introduction"
        start = 0
        while start < len(section):
            piece = section[start:start + max_chars]
            chunks.append({
                "source": source,
                "section": section_title,
                # the document title goes into the text to give the embedding context
                "text": f"{doc_title} — {section_title}\n{piece}",
            })
            if start + max_chars >= len(section):
                break
            start += max_chars - overlap
    return chunks


# ---------------------------------------------------------------- embeddings
@lru_cache(maxsize=1)
def _genai_client() -> genai.Client:
    # Reads the mode from .env: with GOOGLE_API_KEY it uses the Gemini API (AI Studio, free tier);
    # with GOOGLE_GENAI_USE_ENTERPRISE=1 it uses Gemini through Google Cloud (requires billing).
    return genai.Client()


def embed(text: str, task: str) -> list[float]:
    """task = 'RETRIEVAL_DOCUMENT' for chunks, 'RETRIEVAL_QUERY' for the question."""
    resp = _genai_client().models.embed_content(
        model=config.EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type=task, output_dimensionality=config.EMBEDDING_DIM),
    )
    return resp.embeddings[0].values


def _normalize(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12, None)


# ---------------------------------------------------------------- index
def build_index(docs_dir: Path, output: Path = config.INDEX_PATH) -> int:
    chunks = []
    for path in sorted(docs_dir.glob("*.md")):
        chunks += split_into_chunks(path.read_text(encoding="utf-8"), source=path.name)
    for i, c in enumerate(chunks, 1):
        c["vector"] = embed(c["text"], "RETRIEVAL_DOCUMENT")
        print(f"  embedding {i}/{len(chunks)}: {c['source']} › {c['section']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"model": config.EMBEDDING_MODEL, "chunks": chunks}, ensure_ascii=False),
                      encoding="utf-8")
    return len(chunks)


@lru_cache(maxsize=1)
def _load_index() -> tuple[list[dict], np.ndarray]:
    if not config.INDEX_PATH.exists():
        raise FileNotFoundError("Index not found. Run: python scripts/build_index.py")
    data = json.loads(config.INDEX_PATH.read_text(encoding="utf-8"))
    chunks = data["chunks"]
    matrix = _normalize(np.array([c["vector"] for c in chunks], dtype=np.float32))
    return chunks, matrix


def search(question: str, k: int = 3) -> list[dict]:
    chunks, matrix = _load_index()
    q = _normalize(np.array(embed(question, "RETRIEVAL_QUERY"), dtype=np.float32))
    scores = matrix @ q  # cosine similarity (vectors are already normalized)
    best = np.argsort(-scores)[:k]
    return [
        {"source": chunks[i]["source"], "section": chunks[i]["section"],
         "text": chunks[i]["text"], "similarity": round(float(scores[i]), 3)}
        for i in best
    ]


# ---------------------------------------------------------------- agent tool
def search_policies(question: str) -> dict:
    """Searches the store's internal policies (exchanges, returns, refunds,
    shipping, delivery, warranty, payment, cancellation and loyalty program).

    Use it for any question about company rules, deadlines or conditions.
    Answer only from the returned excerpts and cite the source.

    Args:
        question: The user's question, or a rephrasing focused on the rule being looked up.

    Returns:
        A dict with 'status' and the list of the most relevant 'excerpts'
        (source, section, text and similarity).
    """
    try:
        return {"status": "ok", "excerpts": search(question, k=3)}
    except Exception as e:
        return {"status": "error", "message": str(e)[:500]}
