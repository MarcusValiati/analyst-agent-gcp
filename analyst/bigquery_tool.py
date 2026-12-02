"""Agent tools for querying BigQuery safely."""

import re
from functools import lru_cache

from google.cloud import bigquery

from . import config

# Keywords that must never appear in a read-only query.
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|merge|drop|create|alter|truncate|grant|revoke|call|execute|declare|set)\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _client() -> bigquery.Client:
    return bigquery.Client(project=config.PROJECT_ID or None)


def validate_sql(sql: str) -> str | None:
    """Return an error message if the SQL is not allowed, or None if it is fine."""
    clean = sql.strip().rstrip(";").strip()
    if not clean:
        return "Empty SQL."
    if ";" in clean:
        return "Only one query at a time (no ';' in the middle)."
    if not re.match(r"^(select|with)\b", clean, re.IGNORECASE):
        return "Only SELECT (or WITH ... SELECT) queries are allowed."
    if _FORBIDDEN.search(clean):
        return "The query contains statements that modify data, which is not allowed."
    return None


def query_data(sql: str) -> dict:
    """Runs a read-only SQL query on BigQuery over the e-commerce dataset.

    Use it for any question about numbers, sales, orders, products, customers,
    returns or rankings. Write BigQuery Standard SQL, always with fully qualified
    table names, for example `bigquery-public-data.thelook_ecommerce.orders`.

    Args:
        sql: A single SELECT query in BigQuery Standard SQL.

    Returns:
        A dict with 'status' ('ok' or 'error'), the result 'rows' (at most 50),
        'total_rows' and 'mb_processed'; or the error 'message'.
    """
    error = validate_sql(sql)
    if error:
        return {"status": "error", "message": error}

    client = _client()
    sql = sql.strip().rstrip(";")

    try:
        # 1) Dry run: checks syntax, cost and which tables the query reads, at no cost.
        dry = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
        for table in dry.referenced_tables or []:
            name = f"{table.project}.{table.dataset_id}"
            if name != config.DATASET:
                return {"status": "error", "message": f"Only the {config.DATASET} dataset can be queried."}
        if dry.total_bytes_processed and dry.total_bytes_processed > config.MAX_BYTES_BILLED:
            return {"status": "error", "message": "Query too large. Filter or aggregate more."}

        # 2) Real execution, with a cost cap.
        job = client.query(
            sql, job_config=bigquery.QueryJobConfig(maximum_bytes_billed=config.MAX_BYTES_BILLED)
        )
        result = job.result(timeout=60)
        rows = []
        for i, row in enumerate(result):
            if i >= config.MAX_ROWS:
                break
            rows.append({k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                         for k, v in dict(row).items()})
        return {
            "status": "ok",
            "rows": rows,
            "total_rows": result.total_rows,
            "mb_processed": round((job.total_bytes_processed or 0) / 1024**2, 2),
        }
    except Exception as e:  # the error goes back to the LLM, which can fix the SQL and retry
        return {"status": "error", "message": str(e)[:800]}


def get_schema(table: str) -> dict:
    """Lists the columns and types of a table in the e-commerce dataset.

    Use it when you are not sure about a column name before writing SQL.

    Args:
        table: Short table name: orders, order_items, products, users,
            inventory_items, distribution_centers or events.

    Returns:
        A dict with 'status' and the list of 'columns' (name and type).
    """
    if not re.fullmatch(r"[a-z_]+", table or ""):
        return {"status": "error", "message": "Invalid table name."}
    sql = (
        f"SELECT column_name, data_type FROM `{config.DATASET}.INFORMATION_SCHEMA.COLUMNS` "
        f"WHERE table_name = '{table}' ORDER BY ordinal_position"
    )
    try:
        rows = [dict(r) for r in _client().query(sql).result(timeout=30)]
    except Exception as e:
        return {"status": "error", "message": str(e)[:500]}
    if not rows:
        return {"status": "error", "message": f"Table '{table}' not found."}
    return {"status": "ok", "columns": rows}
