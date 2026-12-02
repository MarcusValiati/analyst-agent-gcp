"""Gera o índice vetorial do RAG a partir de docs/politicas/*.md.

Uso (na raiz do projeto):  python scripts/construir_indice.py
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
load_dotenv(RAIZ / "analista" / ".env")  # precisa vir antes de importar o pacote

from analista import config, rag  # noqa: E402

if __name__ == "__main__":
    print(f"Gerando embeddings com {config.EMBEDDING_MODEL} (projeto {config.PROJECT_ID})...")
    n = rag.construir_indice(RAIZ / "docs" / "politicas")
    print(f"Pronto: {n} chunks salvos em {config.INDICE_PATH.relative_to(RAIZ)}")

    print("\nTeste rápido de busca:")
    for t in rag.buscar("Em quantos dias posso devolver uma roupa que não gostei?", k=3):
        print(f"  {t['similaridade']:.3f}  {t['fonte']} › {t['secao']}")
