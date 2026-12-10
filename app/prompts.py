"""All LLM prompts. Each starts with a [TASK:...] marker (handy for tracing and for test fakes).
Templates use string.Template ($NAME) so braces in JSON examples and '$' in data are safe."""
from __future__ import annotations

import json
from string import Template
from typing import Any


def _history_text(history: list[dict] | None) -> str:
    if not history:
        return "(none)"
    lines = []
    for turn in history[-6:]:
        who = "User" if turn.get("role") == "user" else "Assistant"
        lines.append(f"{who}: {str(turn.get('content', ''))[:400]}")
    return "\n".join(lines)


_ROUTE = Template(
    """[TASK:ROUTE]
You are the router of a data-analysis assistant. The user has uploaded tables.

Return ONLY a JSON object:
{"intent": "analytics" | "predictive" | "dataset_info" | "out_of_scope",
 "standalone_question": "<latest message rewritten so it makes sense without the chat history>"}

Intents:
- analytics: questions answered by querying the data (counts, totals, averages, trends, rankings, comparisons, "why did X change" explorations).
- predictive: asks to predict, forecast, classify, score, or find drivers/factors of an outcome using a machine-learning model (e.g. "predict churn", "what drives spend").
- dataset_info: asks what data is available, what tables/columns mean, data quality, or definitions.
- out_of_scope: anything unrelated to the uploaded data (small talk, general knowledge, coding help).
When unsure between analytics and out_of_scope choose analytics.

Available tables: $TABLES

Chat history:
$HISTORY

Latest user message:
$QUESTION
"""
)

_SQL = Template(
    """[TASK:SQL]
You are an expert data analyst writing SQLite SQL.

Database schema:
$SCHEMA

$CONTEXT

Rules:
- Dialect: SQLite. Output exactly ONE read-only SELECT (or WITH ... SELECT) statement.
- Use only the tables and columns listed above, spelled exactly. Double-quote identifiers that are SQL keywords.
- Dates are ISO text (YYYY-MM-DD): use date(), strftime('%Y-%m', col), julianday() for date logic.
- Give every aggregate a readable alias (e.g. AS total_revenue). Use ROUND(x, 2) for averages and ratios.
- For rankings or listings add ORDER BY and LIMIT (default LIMIT 20 unless the user asks otherwise).
- For text filters, use values exactly as shown in the schema samples (case matters); prefer LOWER(col) = 'value' when unsure.
- Rates such as churn rate = AVG(churned) when the flag is 0/1.
- Return ONLY the SQL. No explanation, no markdown.

Question: $QUESTION
"""
)

_REPAIR = Template(
    """[TASK:REPAIR_SQL]
Your previous SQLite query did not work. Fix it.

Database schema:
$SCHEMA

$CONTEXT

Question: $QUESTION

Previous SQL:
$SQL

Problem:
$ERROR

Return ONLY the corrected single SELECT statement. No explanation, no markdown.
"""
)

_SUMMARIZE = Template(
    """[TASK:SUMMARIZE]
You are a data analyst explaining a query result to a business user.

Question: $QUESTION

SQL used:
$SQL

Result ($ROW_COUNT rows$TRUNCATED_NOTE), as CSV:
$RESULT

Write a concise answer (2-4 sentences). Lead with the direct answer, then one useful observation.
Use ONLY numbers that appear in the result; do not invent or extrapolate. If the result is empty, say that no rows matched.
"""
)

_ML_PLAN = Template(
    """[TASK:ML_PLAN]
The user wants a predictive model. Choose the table and target column from the schema.

Schema:
$SCHEMA

$CONTEXT

Return ONLY JSON:
{"table": "<table name>", "target": "<column to predict>", "task": "classification" | "regression",
 "exclude": ["<columns that must not be used as inputs, e.g. IDs or columns derived from the target>"]}

Rules: use exact names from the schema; a 0/1 or category target is classification, a continuous number is regression.
If the user did not make the target clear, pick the most plausible outcome column.

Request: $QUESTION
"""
)

_ML_EXPLAIN = Template(
    """[TASK:ML_EXPLAIN]
You are a data scientist explaining model results to a business stakeholder.

Request: $QUESTION

Results (JSON):
$REPORT

Write 4-6 sentences in plain English covering: what was predicted, which model won and how it compares to the naive baseline,
the held-out performance in business terms, the top 3 drivers, and one caveat (e.g. correlation is not causation, dropped
columns, imbalance, small data). Use ONLY the numbers in the JSON.
"""
)

_DESCRIBE = Template(
    """[TASK:DESCRIBE]
Answer the user's question about the dataset using ONLY the information below.

Schema:
$SCHEMA

$CONTEXT

Question: $QUESTION

Be concise. If the information needed is not present, say what is missing.
"""
)


def route_prompt(question: str, tables: list[str], history: list[dict] | None) -> str:
    return _ROUTE.substitute(TABLES=", ".join(tables) or "(none)", HISTORY=_history_text(history), QUESTION=question)


def sql_prompt(question: str, schema: str, context: str) -> str:
    return _SQL.substitute(SCHEMA=schema, CONTEXT=context, QUESTION=question)


def repair_prompt(question: str, schema: str, context: str, sql: str, error: str) -> str:
    return _REPAIR.substitute(SCHEMA=schema, CONTEXT=context, QUESTION=question, SQL=sql, ERROR=error)


def summarize_prompt(
    question: str, sql: str, columns: list[str], rows: list[list[Any]], row_count: int, truncated: bool
) -> str:
    preview = rows[:25]
    csv_lines = [",".join(columns)] + [",".join("" if v is None else str(v) for v in r) for r in preview]
    return _SUMMARIZE.substitute(
        QUESTION=question,
        SQL=sql,
        ROW_COUNT=row_count,
        TRUNCATED_NOTE=", truncated to the row limit" if truncated else "",
        RESULT="\n".join(csv_lines) + (f"\n... ({row_count - len(preview)} more rows)" if row_count > len(preview) else ""),
    )


def ml_plan_prompt(question: str, schema: str, context: str) -> str:
    return _ML_PLAN.substitute(QUESTION=question, SCHEMA=schema, CONTEXT=context)


def ml_explain_prompt(question: str, report: dict) -> str:
    slim = {
        k: report.get(k)
        for k in (
            "table", "target", "task", "n_rows", "n_features", "metric", "best_model",
            "holdout", "importances", "dropped_columns", "warnings", "class_balance",
        )
    }
    slim["leaderboard"] = [
        {"model": r["model"], "cv_primary": r["cv_primary"]} for r in report.get("leaderboard", [])
    ]
    slim["importances"] = (slim.get("importances") or [])[:5]
    return _ML_EXPLAIN.substitute(QUESTION=question, REPORT=json.dumps(slim, default=str, indent=1))


def describe_prompt(question: str, schema: str, context: str) -> str:
    return _DESCRIBE.substitute(QUESTION=question, SCHEMA=schema, CONTEXT=context)
