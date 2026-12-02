# Agente Analista — Gemini + BigQuery + RAG no Google Cloud

Agente de IA que responde perguntas de negócio em português combinando **dados estruturados**
(BigQuery) e **documentos internos** (RAG sobre políticas da empresa). Construído com o
**Google Agent Development Kit (ADK)**, modelos **Gemini** e publicado no **Cloud Run**.

> Exemplo: *"Qual categoria tem mais itens devolvidos, e qual é o prazo para devolução por arrependimento?"*
> O agente gera e executa o SQL no BigQuery, busca a regra na política de trocas e junta as duas respostas, citando a fonte.

## Arquitetura

```
Usuário ──► Agente ADK (Gemini) ──┬──► consultar_dados ──► BigQuery (thelook_ecommerce)
                                  ├──► ver_esquema     ──► INFORMATION_SCHEMA
                                  └──► buscar_politicas ──► índice vetorial (embeddings Gemini)
                                                              └─ docs/politicas/*.md
Deploy: Cloud Run (API + UI do ADK)      Avaliação: scripts/avaliar.py
```

| Peça | Tecnologia |
|---|---|
| Orquestração do agente | Google ADK (`LlmAgent` com 3 ferramentas) |
| LLM | Gemini (`gemini-2.5-flash`, configurável) via Google Cloud |
| Dados | BigQuery, dataset público `bigquery-public-data.thelook_ecommerce` |
| RAG | chunking por seção + `gemini-embedding-001` + similaridade de cosseno |
| Deploy | Cloud Run (`adk deploy cloud_run`) |
| Avaliação | 15 perguntas com gabarito: acurácia, roteamento, recall@3 e latência |

## Decisões técnicas

- **SQL seguro:** só `SELECT`, uma consulta por vez, *dry run* antes de executar para checar
  custo e confirmar que só o dataset permitido é lido, e teto de bytes cobrados por consulta.
- **Autocorreção:** erros do BigQuery voltam para o modelo, que corrige o SQL e tenta de novo.
- **RAG por seção:** cada seção das políticas vira um chunk, com o título do documento no texto
  para dar contexto ao embedding. Embeddings com `task_type` diferente para documento e pergunta.
- **Índice em memória:** com ~25 chunks, numpy é suficiente e não tem custo fixo. Para milhares
  de documentos, o próximo passo é a busca vetorial do BigQuery ou o Vector Search do Google Cloud.
- **Gabarito vivo na avaliação:** as perguntas de dados são conferidas contra uma consulta SQL de
  gabarito executada na hora, então a avaliação continua válida mesmo com os dados mudando.

## Resultados da avaliação

<!-- Preencha com a saída de `python scripts/avaliar.py` -->

| Métrica | Valor |
|---|---|
| Acurácia da resposta | |
| Acurácia de roteamento (ferramenta certa) | |
| Recall@3 do RAG | |
| Latência mediana | |

## Como rodar

Pré-requisitos: Python 3.11+, Google Cloud SDK (`gcloud`) e um projeto GCP. Funciona sem cartão: BigQuery no modo sandbox e Gemini pelo plano gratuito do Google AI Studio (chave de API). Com billing ativo, dá para usar o Gemini pelo Google Cloud e fazer o deploy no Cloud Run (veja `analista/.env.example`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
gcloud auth application-default login
cp analista/.env.example analista/.env      # coloque a chave do AI Studio e o ID do projeto
python scripts/construir_indice.py          # gera os embeddings das políticas
adk web .                                   # abre a interface em http://localhost:8000
python scripts/avaliar.py                   # roda a avaliação
```

Deploy (exige billing ativo):

```bash
adk deploy cloud_run --project SEU-PROJECT-ID --region us-central1 \
  --service_name agente-analista --with_ui \
  --env GOOGLE_GENAI_USE_ENTERPRISE=1 --env GOOGLE_CLOUD_PROJECT=SEU-PROJECT-ID \
  --env GOOGLE_CLOUD_LOCATION=us-central1 ./analista
```

## Próximos passos

- CI no GitHub Actions rodando a avaliação a cada push, com acurácia mínima (`python scripts/avaliar.py 0.8`).
- LLM-as-a-judge para avaliar a qualidade das respostas abertas.
- Migrar o índice para a busca vetorial do BigQuery e ingerir PDFs do Cloud Storage.
- Logs estruturados de cada passo do agente com Cloud Trace (`--trace_to_cloud`).

---
As políticas em `docs/politicas/` são fictícias, criadas para o projeto. Os dados são do dataset público TheLook (sintético).
