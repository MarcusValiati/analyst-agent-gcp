"""RAG simples: chunking dos documentos, embeddings com o Gemini e busca por similaridade."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from google import genai
from google.genai import types

from . import config


# ---------------------------------------------------------------- chunking
def dividir_em_chunks(texto: str, fonte: str, max_chars: int = 900, sobreposicao: int = 150) -> list[dict]:
    """Divide um documento markdown em pedaços, respeitando as seções (## ...).

    Cada seção vira um chunk; seções muito longas são quebradas em janelas com
    sobreposição para não cortar uma regra no meio sem contexto.
    """
    titulo_doc = ""
    m = re.search(r"^# (.+)$", texto, re.MULTILINE)
    if m:
        titulo_doc = m.group(1).strip()

    secoes = re.split(r"(?=^## )", texto, flags=re.MULTILINE)
    chunks = []
    for secao in secoes:
        secao = secao.strip()
        if not secao or secao.startswith("# "):
            # parte antes da primeira seção (título + introdução)
            secao = re.sub(r"^# .+$", "", secao, flags=re.MULTILINE).strip()
            if not secao:
                continue
        titulo_secao = secao.splitlines()[0].lstrip("# ").strip() if secao.startswith("## ") else "Introdução"
        inicio = 0
        while inicio < len(secao):
            pedaco = secao[inicio:inicio + max_chars]
            chunks.append({
                "fonte": fonte,
                "secao": titulo_secao,
                # o título do documento entra no texto para dar contexto ao embedding
                "texto": f"{titulo_doc} — {titulo_secao}\n{pedaco}",
            })
            if inicio + max_chars >= len(secao):
                break
            inicio += max_chars - sobreposicao
    return chunks


# ---------------------------------------------------------------- embeddings
@lru_cache(maxsize=1)
def _cliente_genai() -> genai.Client:
    # Lê o modo do .env: com GOOGLE_API_KEY usa a API do Gemini (AI Studio, plano gratuito);
    # com GOOGLE_GENAI_USE_ENTERPRISE=1 usa o Gemini pelo Google Cloud (precisa de billing).
    return genai.Client()


def gerar_embedding(texto: str, tipo: str) -> list[float]:
    """tipo = 'RETRIEVAL_DOCUMENT' para os chunks, 'RETRIEVAL_QUERY' para a pergunta."""
    resp = _cliente_genai().models.embed_content(
        model=config.EMBEDDING_MODEL,
        contents=texto,
        config=types.EmbedContentConfig(task_type=tipo, output_dimensionality=config.EMBEDDING_DIM),
    )
    return resp.embeddings[0].values


def _normalizar(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=-1, keepdims=True), 1e-12, None)


# ---------------------------------------------------------------- índice
def construir_indice(pasta_docs: Path, saida: Path = config.INDICE_PATH) -> int:
    chunks = []
    for arquivo in sorted(pasta_docs.glob("*.md")):
        chunks += dividir_em_chunks(arquivo.read_text(encoding="utf-8"), fonte=arquivo.name)
    for i, c in enumerate(chunks, 1):
        c["vetor"] = gerar_embedding(c["texto"], "RETRIEVAL_DOCUMENT")
        print(f"  embedding {i}/{len(chunks)}: {c['fonte']} › {c['secao']}")
    saida.parent.mkdir(parents=True, exist_ok=True)
    saida.write_text(json.dumps({"modelo": config.EMBEDDING_MODEL, "chunks": chunks}, ensure_ascii=False),
                     encoding="utf-8")
    return len(chunks)


@lru_cache(maxsize=1)
def _carregar_indice() -> tuple[list[dict], np.ndarray]:
    if not config.INDICE_PATH.exists():
        raise FileNotFoundError("Índice não encontrado. Rode: python scripts/construir_indice.py")
    dados = json.loads(config.INDICE_PATH.read_text(encoding="utf-8"))
    chunks = dados["chunks"]
    matriz = _normalizar(np.array([c["vetor"] for c in chunks], dtype=np.float32))
    return chunks, matriz


def buscar(pergunta: str, k: int = 3) -> list[dict]:
    chunks, matriz = _carregar_indice()
    q = _normalizar(np.array(gerar_embedding(pergunta, "RETRIEVAL_QUERY"), dtype=np.float32))
    scores = matriz @ q  # similaridade de cosseno (vetores já normalizados)
    melhores = np.argsort(-scores)[:k]
    return [
        {"fonte": chunks[i]["fonte"], "secao": chunks[i]["secao"],
         "texto": chunks[i]["texto"], "similaridade": round(float(scores[i]), 3)}
        for i in melhores
    ]


# ---------------------------------------------------------------- ferramenta do agente
def buscar_politicas(pergunta: str) -> dict:
    """Busca trechos das políticas internas da loja (troca, devolução, reembolso,
    frete, entrega, garantia, pagamento, cancelamento e programa de fidelidade).

    Use para qualquer pergunta sobre regras, prazos ou condições da empresa.
    Responda apenas com base nos trechos retornados e cite a fonte.

    Args:
        pergunta: A pergunta do usuário ou uma reformulação focada na regra procurada.

    Returns:
        Um dicionário com 'status' e a lista de 'trechos' mais relevantes
        (fonte, seção, texto e similaridade).
    """
    try:
        return {"status": "ok", "trechos": buscar(pergunta, k=3)}
    except Exception as e:
        return {"status": "erro", "mensagem": str(e)[:500]}
