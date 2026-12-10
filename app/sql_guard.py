"""Static safety checks for LLM-generated SQL. Defence in depth: the database
connection is ALSO opened read-only with a SQLite authorizer (see datastore.py)."""
from __future__ import annotations

import re


class SQLGuardError(ValueError):
    """Raised when a query is not a single, read-only SELECT."""


# NOTE: "replace" is intentionally NOT listed: REPLACE() is a legitimate string function,
# and a statement starting with REPLACE is already rejected by the first-keyword check.
_FORBIDDEN = {
    "insert", "update", "delete", "drop", "alter", "create", "attach", "detach",
    "pragma", "vacuum", "reindex", "truncate", "grant", "revoke",
}


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"--[^\n]*", " ", sql)
    return sql


def _strip_string_literals(sql: str) -> str:
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    sql = re.sub(r'"(?:[^"]|"")*"', '""', sql)
    return sql


def validate_sql(sql: str) -> str:
    """Return the cleaned SQL (no trailing semicolon) or raise SQLGuardError."""
    if not sql or not sql.strip():
        raise SQLGuardError("The SQL query is empty.")
    cleaned = _strip_comments(sql).strip()
    cleaned = cleaned.rstrip(";").strip()
    if not cleaned:
        raise SQLGuardError("The SQL query is empty.")

    skeleton = _strip_string_literals(cleaned)
    if ";" in skeleton:
        raise SQLGuardError("Only a single SQL statement is allowed.")

    first = re.match(r"\s*([A-Za-z]+)", skeleton)
    if not first or first.group(1).lower() not in {"select", "with"}:
        raise SQLGuardError("Only read-only SELECT queries are allowed.")

    words = set(re.findall(r"[A-Za-z_]+", skeleton.lower()))
    bad = sorted(words & _FORBIDDEN)
    if bad:
        raise SQLGuardError(f"Forbidden keyword(s) in query: {', '.join(bad)}.")
    return cleaned


def extract_sql(text: str | None) -> str:
    """Pull a SQL statement out of an LLM reply (handles ```sql fences and chatter)."""
    if not text:
        return ""
    fenced = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    body = fenced.group(1) if fenced else text
    body = body.strip()
    match = re.search(r"\b(select|with)\b", body, flags=re.IGNORECASE)
    if match:
        body = body[match.start():]
    return body.strip()
