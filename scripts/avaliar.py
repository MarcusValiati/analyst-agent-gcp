"""Avaliação automática do agente.

Para cada pergunta de eval/perguntas.json mede:
  1. Roteamento: o agente chamou as ferramentas esperadas (e nenhuma em perguntas fora do escopo)?
  2. Recuperação (RAG): o documento certo aparece entre os 3 trechos buscados? (recall@3)
  3. Resposta: o valor do gabarito SQL e/ou as palavras-chave aparecem na resposta final?
  4. Latência de cada pergunta.

Uso (na raiz do projeto):  python scripts/avaliar.py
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

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
load_dotenv(RAIZ / "analista" / ".env")

from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.genai import types  # noqa: E402

from analista import rag  # noqa: E402
from analista.agent import root_agent  # noqa: E402
from analista.bigquery_tool import _cliente  # noqa: E402

APP = "analista_eval"
USUARIO = "avaliador"


# ---------------------------------------------------------------- utilidades de comparação
def normalizar(texto: str) -> str:
    """minúsculas, sem acentos e sem separador de milhar/decimal entre dígitos (1.500 -> 1500)."""
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r"(?<=\d)[.,](?=\d)", "", texto)


def numeros_no_texto(texto: str) -> list[float]:
    """Extrai números escritos em formato brasileiro (1.234,56) ou americano (1,234.56)."""
    numeros = []
    for bruto in re.findall(r"\d[\d.,]*", texto):
        bruto = bruto.rstrip(".,")
        candidatos = {bruto.replace(".", "").replace(",", "."), bruto.replace(",", "")}
        for c in candidatos:
            try:
                numeros.append(float(c))
            except ValueError:
                pass
    return numeros


def valor_aparece(valor, resposta: str) -> bool:
    if isinstance(valor, (int, float)):
        return any(abs(n - valor) <= max(0.5, abs(valor) * 0.01) for n in numeros_no_texto(resposta))
    return normalizar(str(valor)) in normalizar(resposta)


def gabarito(sql: str):
    linha = next(iter(_cliente().query(sql).result()))
    return list(dict(linha).values())[0]


# ---------------------------------------------------------------- execução do agente
async def perguntar(runner: Runner, sessoes: InMemorySessionService, pergunta: str) -> tuple[str, list[str]]:
    sessao = await sessoes.create_session(app_name=APP, user_id=USUARIO)
    msg = types.Content(role="user", parts=[types.Part(text=pergunta)])
    ferramentas, resposta = [], ""
    async for evento in runner.run_async(user_id=USUARIO, session_id=sessao.id, new_message=msg):
        ferramentas += [fc.name for fc in evento.get_function_calls()]
        if evento.is_final_response() and evento.content and evento.content.parts:
            resposta = "".join(p.text or "" for p in evento.content.parts)
    return resposta, ferramentas


async def main():
    casos = json.loads((RAIZ / "eval" / "perguntas.json").read_text(encoding="utf-8"))
    sessoes = InMemorySessionService()
    runner = Runner(agent=root_agent, app_name=APP, session_service=sessoes)

    # Pausa entre perguntas para não estourar o limite por minuto do plano gratuito do Gemini.
    pausa = float(os.getenv("AVALIAR_PAUSA_S", "15"))

    resultados = []
    for n, caso in enumerate(casos):
        if n:
            await asyncio.sleep(pausa)
        print(f"\n[{caso['id']}] {caso['pergunta']}")
        inicio = time.perf_counter()
        try:
            resposta, ferramentas = await perguntar(runner, sessoes, caso["pergunta"])
        except Exception as e:
            resposta, ferramentas = f"ERRO: {e}", []
        latencia = time.perf_counter() - inicio

        esperadas = set(caso["ferramentas_esperadas"])
        usadas = set(ferramentas) - {"ver_esquema"}  # ver_esquema é auxiliar, não conta
        roteamento_ok = usadas == esperadas

        checagens = []
        if "sql_gabarito" in caso:
            valor = gabarito(caso["sql_gabarito"])
            checagens.append(valor_aparece(valor, resposta))
            caso["valor_gabarito"] = valor
        if "palavras_chave" in caso:
            checagens.append(all(normalizar(p) in normalizar(resposta) for p in caso["palavras_chave"]))
        resposta_ok = all(checagens) if checagens else roteamento_ok

        recall = None
        if "fonte_esperada" in caso:
            fontes = [t["fonte"] for t in rag.buscar(caso["pergunta"], k=3)]
            recall = caso["fonte_esperada"] in fontes

        r = {
            "id": caso["id"], "tipo": caso["tipo"], "pergunta": caso["pergunta"],
            "ferramentas_usadas": ferramentas, "roteamento_ok": roteamento_ok,
            "resposta_ok": resposta_ok, "recall@3": recall,
            "valor_gabarito": caso.get("valor_gabarito"), "latencia_s": round(latencia, 2),
            "resposta": resposta,
        }
        resultados.append(r)
        print(f"   ferramentas={ferramentas}  roteamento={'OK' if roteamento_ok else 'FALHA'}  "
              f"resposta={'OK' if resposta_ok else 'FALHA'}  recall@3={recall}  {latencia:.1f}s")

    # ---------------------------------------------------------------- resumo
    def taxa(chave):
        vals = [r[chave] for r in resultados if r[chave] is not None]
        return sum(vals) / len(vals) if vals else float("nan")

    resumo = {
        "data": datetime.now().isoformat(timespec="seconds"),
        "n_perguntas": len(resultados),
        "acuracia_resposta": round(taxa("resposta_ok"), 3),
        "acuracia_roteamento": round(taxa("roteamento_ok"), 3),
        "recall@3_rag": round(taxa("recall@3"), 3),
        "latencia_mediana_s": round(statistics.median(r["latencia_s"] for r in resultados), 2),
    }
    print("\n" + "=" * 60)
    for k, v in resumo.items():
        print(f"{k:>22}: {v}")

    saida = RAIZ / "eval" / "resultados.json"
    saida.write_text(json.dumps({"resumo": resumo, "casos": resultados}, ensure_ascii=False, indent=2,
                                default=str), encoding="utf-8")
    print(f"\nDetalhes salvos em {saida.relative_to(RAIZ)}")

    minimo = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0  # usado no CI: python scripts/avaliar.py 0.8
    if resumo["acuracia_resposta"] < minimo:
        sys.exit(f"Acurácia {resumo['acuracia_resposta']} abaixo do mínimo {minimo}")


if __name__ == "__main__":
    asyncio.run(main())
