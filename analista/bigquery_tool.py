"""Ferramentas do agente para consultar o BigQuery com segurança."""

import re
from functools import lru_cache

from google.cloud import bigquery

from . import config

# Palavras que nunca devem aparecer numa consulta somente-leitura.
_PROIBIDAS = re.compile(
    r"\b(insert|update|delete|merge|drop|create|alter|truncate|grant|revoke|call|execute|declare|set)\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _cliente() -> bigquery.Client:
    return bigquery.Client(project=config.PROJECT_ID or None)


def validar_sql(sql: str) -> str | None:
    """Devolve uma mensagem de erro se o SQL não for permitido, ou None se estiver ok."""
    limpo = sql.strip().rstrip(";").strip()
    if not limpo:
        return "SQL vazio."
    if ";" in limpo:
        return "Apenas uma consulta por vez (sem ';' no meio)."
    if not re.match(r"^(select|with)\b", limpo, re.IGNORECASE):
        return "Apenas consultas SELECT (ou WITH ... SELECT) são permitidas."
    if _PROIBIDAS.search(limpo):
        return "A consulta contém comandos que alteram dados, o que não é permitido."
    return None


def consultar_dados(sql: str) -> dict:
    """Executa uma consulta SQL (somente leitura) no BigQuery sobre o dataset de e-commerce.

    Use para qualquer pergunta sobre números, vendas, pedidos, produtos, clientes,
    devoluções ou rankings. Escreva SQL padrão do BigQuery, sempre com o nome completo
    das tabelas, por exemplo `bigquery-public-data.thelook_ecommerce.orders`.

    Args:
        sql: Uma única consulta SELECT em SQL padrão do BigQuery.

    Returns:
        Um dicionário com 'status' ('ok' ou 'erro'), as 'linhas' do resultado
        (no máximo 50), o 'total_linhas' e os 'mb_processados'; ou a 'mensagem' de erro.
    """
    erro = validar_sql(sql)
    if erro:
        return {"status": "erro", "mensagem": erro}

    cliente = _cliente()
    sql = sql.strip().rstrip(";")

    try:
        # 1) Dry run: confere sintaxe, custo e quais tabelas a consulta lê, sem gastar nada.
        dry = cliente.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
        for tabela in dry.referenced_tables or []:
            nome = f"{tabela.project}.{tabela.dataset_id}"
            if nome != config.DATASET:
                return {"status": "erro", "mensagem": f"Só é permitido consultar o dataset {config.DATASET}."}
        if dry.total_bytes_processed and dry.total_bytes_processed > config.MAX_BYTES_BILLED:
            return {"status": "erro", "mensagem": "Consulta grande demais. Filtre ou agregue mais."}

        # 2) Execução real, com teto de custo.
        job = cliente.query(
            sql, job_config=bigquery.QueryJobConfig(maximum_bytes_billed=config.MAX_BYTES_BILLED)
        )
        resultado = job.result(timeout=60)
        linhas = []
        for i, linha in enumerate(resultado):
            if i >= config.MAX_LINHAS:
                break
            linhas.append({k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                           for k, v in dict(linha).items()})
        return {
            "status": "ok",
            "linhas": linhas,
            "total_linhas": resultado.total_rows,
            "mb_processados": round((job.total_bytes_processed or 0) / 1024**2, 2),
        }
    except Exception as e:  # o erro volta para a LLM, que pode corrigir o SQL e tentar de novo
        return {"status": "erro", "mensagem": str(e)[:800]}


def ver_esquema(tabela: str) -> dict:
    """Lista as colunas e tipos de uma tabela do dataset de e-commerce.

    Use quando não tiver certeza do nome de uma coluna antes de escrever o SQL.

    Args:
        tabela: Nome curto da tabela: orders, order_items, products, users,
            inventory_items, distribution_centers ou events.

    Returns:
        Um dicionário com 'status' e a lista de 'colunas' (nome e tipo).
    """
    if not re.fullmatch(r"[a-z_]+", tabela or ""):
        return {"status": "erro", "mensagem": "Nome de tabela inválido."}
    sql = (
        f"SELECT column_name, data_type FROM `{config.DATASET}.INFORMATION_SCHEMA.COLUMNS` "
        f"WHERE table_name = '{tabela}' ORDER BY ordinal_position"
    )
    try:
        linhas = [dict(l) for l in _cliente().query(sql).result(timeout=30)]
    except Exception as e:
        return {"status": "erro", "mensagem": str(e)[:500]}
    if not linhas:
        return {"status": "erro", "mensagem": f"Tabela '{tabela}' não encontrada."}
    return {"status": "ok", "colunas": linhas}
