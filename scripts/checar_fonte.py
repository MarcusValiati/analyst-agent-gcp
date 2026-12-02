"""Mede a consistência da linha "Fonte:" nas respostas da última avaliação.

Formato esperado (última linha da resposta):
  Fonte: BigQuery (tabela1, tabela2)
  Fonte: Política (arquivo.md, seção)
  Fonte: BigQuery (tabela1) | Política (arquivo.md, seção)

Uso (na raiz do projeto):  python scripts/checar_fonte.py
"""

import json
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
PARTE = re.compile(r"^(BigQuery|Política) \([^()]+\)$")


def fonte_ok(resposta: str) -> bool:
    linhas = [l.strip() for l in resposta.strip().splitlines() if l.strip()]
    if not linhas or not linhas[-1].startswith("Fonte: "):
        return False
    partes = linhas[-1].removeprefix("Fonte: ").rstrip(".").split(" | ")
    return all(PARTE.match(p.strip().strip("*`")) for p in partes)


casos = json.loads((RAIZ / "eval" / "resultados.json").read_text(encoding="utf-8"))["casos"]
casos = [c for c in casos if c["ferramentas_usadas"]]  # perguntas fora do escopo não têm fonte
ok = 0
for c in casos:
    certo = fonte_ok(c["resposta"])
    ok += certo
    ultima = c["resposta"].strip().splitlines()[-1] if c["resposta"].strip() else ""
    print(f"{'OK   ' if certo else 'FALHA'} {c['id']:<14} {ultima[:90]}")
print(f"\nConsistência da fonte: {ok}/{len(casos)} = {ok / len(casos):.0%}")
