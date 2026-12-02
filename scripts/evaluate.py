"""Automatic evaluation of the agent.

For each question in eval/questions.json it measures:
  1. Routing: did the agent call the expected tools (and none for out-of-scope questions)?
  2. Retrieval (RAG): is the right document among the 3 retrieved excerpts? (recall@3)
  3. Answer: do the reference SQL value and/or the keywords appear in the final answer?
  4. Latency of each question.

Usage (from the project root):  python scripts/evaluate.py [min_accuracy]
"""

import asyncio
import json
import os
import re
import statistics
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / "analyst" / ".env")

from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.genai import types  # noqa: E402

from analyst import rag  # noqa: E402
from analyst.agent import root_agent  # noqa: E402
from analyst.bigquery_tool import _client  # noqa: E402

APP = "analyst_eval"
USER = "evaluator"


# ---------------------------------------------------------------- comparison helpers
def normalize(text: str) -> str:
    """Lowercase, no accents and no thousands/decimal separator between digits (1,500 -> 1500)."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"(?<=\d)[.,](?=\d)", "", text)


def numbers_in_text(text: str) -> list[float]:
    """Extracts numbers written in US (1,234.56) or Brazilian (1.234,56) format."""
    numbers = []
    for raw in re.findall(r"\d[\d.,]*", text):
        raw = raw.rstrip(".,")
        for candidate in {raw.replace(",", ""), raw.replace(".", "").replace(",", ".")}:
            try:
                numbers.append(float(candidate))
            except ValueError:
                pass
    return numbers


def value_in_answer(value, answer: str) -> bool:
    if isinstance(value, (int, float)):
        return any(abs(n - value) <= max(0.5, abs(value) * 0.01) for n in numbers_in_text(answer))
    return normalize(str(value)) in normalize(answer)


def keyword_in_answer(keyword, answer: str) -> bool:
    """A keyword is a string, or a list of accepted alternatives (any of them counts)."""
    options = keyword if isinstance(keyword, list) else [keyword]
    return any(normalize(k) in normalize(answer) for k in options)


def reference_value(sql: str):
    row = next(iter(_client().query(sql).result()))
    return list(dict(row).values())[0]


# ---------------------------------------------------------------- running the agent
async def ask(runner: Runner, sessions: InMemorySessionService, question: str) -> tuple[str, list[str]]:
    session = await sessions.create_session(app_name=APP, user_id=USER)
    msg = types.Content(role="user", parts=[types.Part(text=question)])
    tools, answer = [], ""
    async for event in runner.run_async(user_id=USER, session_id=session.id, new_message=msg):
        tools += [fc.name for fc in event.get_function_calls()]
        if event.is_final_response() and event.content and event.content.parts:
            answer = "".join(p.text or "" for p in event.content.parts)
    return answer, tools


async def main():
    cases = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    sessions = InMemorySessionService()
    runner = Runner(agent=root_agent, app_name=APP, session_service=sessions)

    # Pause between questions so the Gemini free tier per-minute limit is not exceeded.
    pause = float(os.getenv("EVAL_PAUSE_S", "15"))

    results = []
    for n, case in enumerate(cases):
        if n:
            await asyncio.sleep(pause)
        print(f"\n[{case['id']}] {case['question']}")
        start = time.perf_counter()
        try:
            answer, tools = await ask(runner, sessions, case["question"])
        except Exception as e:
            answer, tools = f"ERROR: {e}", []
        latency = time.perf_counter() - start

        expected = set(case["expected_tools"])
        used = set(tools) - {"get_schema"}  # get_schema is a helper, it does not count
        routing_ok = used == expected

        checks = []
        if "reference_sql" in case:
            value = reference_value(case["reference_sql"])
            checks.append(value_in_answer(value, answer))
            case["reference_value"] = value
        if "keywords" in case:
            checks.append(all(keyword_in_answer(k, answer) for k in case["keywords"]))
        answer_ok = all(checks) if checks else routing_ok

        recall = None
        if "expected_source" in case:
            sources = [hit["source"] for hit in rag.search(case["question"], k=3)]
            recall = case["expected_source"] in sources

        r = {
            "id": case["id"], "type": case["type"], "question": case["question"],
            "tools_used": tools, "routing_ok": routing_ok,
            "answer_ok": answer_ok, "recall@3": recall,
            "reference_value": case.get("reference_value"), "latency_s": round(latency, 2),
            "answer": answer,
        }
        results.append(r)
        print(f"   tools={tools}  routing={'OK' if routing_ok else 'FAIL'}  "
              f"answer={'OK' if answer_ok else 'FAIL'}  recall@3={recall}  {latency:.1f}s")

    # ---------------------------------------------------------------- summary
    def rate(key):
        vals = [r[key] for r in results if r[key] is not None]
        return sum(vals) / len(vals) if vals else float("nan")

    summary = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "model": root_agent.model,
        "n_questions": len(results),
        "answer_accuracy": round(rate("answer_ok"), 3),
        "routing_accuracy": round(rate("routing_ok"), 3),
        "rag_recall@3": round(rate("recall@3"), 3),
        "median_latency_s": round(statistics.median(r["latency_s"] for r in results), 2),
    }
    print("\n" + "=" * 60)
    for k, v in summary.items():
        print(f"{k:>20}: {v}")

    output = ROOT / "eval" / "results.json"
    output.write_text(json.dumps({"summary": summary, "cases": results}, ensure_ascii=False, indent=2,
                                 default=str), encoding="utf-8")
    print(f"\nDetails saved to {output.relative_to(ROOT)}")

    minimum = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0  # used in CI: python scripts/evaluate.py 0.8
    if summary["answer_accuracy"] < minimum:
        sys.exit(f"Accuracy {summary['answer_accuracy']} below the minimum {minimum}")


if __name__ == "__main__":
    asyncio.run(main())
