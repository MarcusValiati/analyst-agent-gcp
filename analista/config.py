"""Configurações centrais do agente (lidas de variáveis de ambiente / .env)."""

import os
from pathlib import Path

# Projeto GCP onde as consultas do BigQuery são cobradas e o Gemini é chamado.
PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", "")
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")

# Modelos (troque aqui se o Google lançar versões novas).
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))

# Dataset público usado pelo agente.
DATASET = "bigquery-public-data.thelook_ecommerce"

# Limites de segurança para o SQL gerado pela LLM.
MAX_BYTES_BILLED = int(os.getenv("MAX_BYTES_BILLED", str(2 * 1024**3)))  # 2 GB por consulta
MAX_LINHAS = int(os.getenv("MAX_LINHAS", "50"))

# Onde fica o índice vetorial do RAG (gerado por scripts/construir_indice.py).
INDICE_PATH = Path(__file__).parent / "rag_index" / "indice.json"
