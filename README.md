# Analyst Agent — Gemini + BigQuery + RAG on Google Cloud

An AI agent that answers business questions by combining **structured data** (BigQuery)
and **internal documents** (RAG over company policies). Built with the
**Google Agent Development Kit (ADK)** and **Gemini** models, and ready to deploy on **Cloud Run**.
It answers in the language of the question (English or Portuguese).

> Example: *"Which category has the most returned items, and what is the deadline for change-of-mind returns?"*
> The agent writes and runs the SQL on BigQuery, looks up the rule in the exchange policy and combines both answers, citing the source.

## Architecture

```
User ──► ADK agent (Gemini) ──┬──► query_data      ──► BigQuery (thelook_ecommerce)
                              ├──► get_schema      ──► INFORMATION_SCHEMA
                              └──► search_policies ──► vector index (Gemini embeddings)
                                                         └─ docs/policies/*.md
Deploy: Cloud Run (ADK API + UI)          Evaluation: scripts/evaluate.py
```

| Component | Technology |
|---|---|
| Agent orchestration | Google ADK (`LlmAgent` with 3 tools) |
| LLM | Gemini (`gemini-3.5-flash-lite`, configurable in `.env`) via Google AI Studio |
| Data | BigQuery, public dataset `bigquery-public-data.thelook_ecommerce` |
| RAG | section-based chunking + `gemini-embedding-001` + cosine similarity |
| Deploy | Ready for Cloud Run (`adk deploy cloud_run`); runs locally with `adk web` |
| Evaluation | 20 questions with answer keys: accuracy, routing, recall@3, source format and latency |

## Technical decisions

- **Safe SQL:** `SELECT` only, one query at a time, a *dry run* before execution to check cost
  and confirm that only the allowed dataset is read, and a cap on bytes billed per query.
- **Self-correction:** BigQuery errors go back to the model, which fixes the SQL and retries.
- **Section-based RAG:** each policy section becomes one chunk, with the document title in the text
  to give the embedding context. Different embedding `task_type` for documents and questions.
- **In-memory index:** with ~25 chunks, numpy is enough and has no fixed cost. For thousands of
  documents, the next step is BigQuery vector search or Google Cloud Vector Search.
- **Live answer keys:** data questions are checked against a reference SQL query run at evaluation
  time, so the evaluation stays valid even as the data changes.

## Evaluation results

Model `gemini-3.5-flash-lite`, 20 questions, evaluated on 2026-12-02.

| Metric | Value |
|---|---|
| Answer accuracy | 100% (20/20) |
| Routing accuracy (right tool) | 100% |
| RAG recall@3 | 100% |
| Source-format consistency | 100% (18/18) |
| Median latency | 3.6 s |

How I got here:

| Round | Change | Result |
|---|---|---|
| 1 | 15 basic questions: data, policies, mixed and out of scope | 15/15 |
| 2 | +3 hard cases: rate instead of count, filtering by year, data that contradicts the policy | 18/18 |
| 3 | Instruction to standardize source citations; +2 tests (prompt injection and a question the policies don't answer) | source format from 29% to 100%; accuracy dropped to 90% (18/20) |
| 4 | Analysis of the 2 failures: one answer key was too strict (fixed in the test) and one was a real gap, the agent applied a general rule without saying so (fixed in the instruction) | 20/20 |
| 5 | Project translated to English; explicit rule for citing two policies | source format 100%; accuracy dropped to 85% (17/20): 2 answer keys too strict ("30 calendar days") and 1 real failure, the agent answered an English question in Portuguese |
| 6 | Answer keys accept both wordings; language rule made explicit and moved to the top of the rules | 20/20 |

Rounds 1 to 4 ran on the original Portuguese version of the project.

**Business finding:** the data shows 1,141 returned swimwear items, even though the policy does not allow
change-of-mind returns for that category. At a real client, this would call for checking whether those
returns were for defects or whether the policy is not being enforced.

## How to run

Requirements: Python 3.11+, the Google Cloud SDK (`gcloud`) and a GCP project. It works without a credit
card: BigQuery in sandbox mode and Gemini on the Google AI Studio free tier (API key). With billing enabled,
you can use Gemini through Google Cloud and deploy to Cloud Run (see `analyst/.env.example`).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
gcloud auth application-default login
cp analyst/.env.example analyst/.env       # add your AI Studio key and project ID
python scripts/build_index.py              # embeds the policies
adk web .                                  # opens the UI at http://localhost:8000
python scripts/evaluate.py                 # runs the evaluation
python scripts/check_source.py             # checks the source-citation format
```

Deploy (requires billing):

```bash
adk deploy cloud_run --project YOUR-PROJECT-ID --region us-central1 \
  --service_name analyst-agent --with_ui \
  --env GOOGLE_GENAI_USE_ENTERPRISE=1 --env GOOGLE_CLOUD_PROJECT=YOUR-PROJECT-ID \
  --env GOOGLE_CLOUD_LOCATION=us-central1 ./analyst
```

## Next steps

- CI on GitHub Actions running the evaluation on every push, with a minimum accuracy (`python scripts/evaluate.py 0.9`).
- LLM-as-a-judge to grade open-ended answers.
- Move the index to BigQuery vector search and ingest PDFs from Cloud Storage.
- Structured logs of each agent step with Cloud Trace (`--trace_to_cloud`).

---
The policies in `docs/policies/` are fictional, written for this project. The data comes from the public TheLook dataset (synthetic).
