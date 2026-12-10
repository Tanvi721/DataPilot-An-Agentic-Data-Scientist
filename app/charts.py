"""Deterministic chart suggestion from a query result (no LLM -> no hallucinated columns)."""
from __future__ import annotations

import re
from typing import Any

_ISO = re.compile(r"^\d{4}-\d{2}(-\d{2})?")


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _column_kind(values: list[Any]) -> str:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "empty"
    if all(_is_number(v) for v in non_null):
        return "number"
    if all(isinstance(v, str) and _ISO.match(v) for v in non_null):
        return "date"
    return "category"


def suggest_chart(columns: list[str], rows: list[list[Any]], question: str = "") -> dict | None:
    """Return {"type", "x", "y", "color"?, "title"} or None when a chart would not help."""
    if len(rows) < 2 or len(columns) < 2 or len(rows) > 500:
        return None
    kinds = [_column_kind([r[i] for r in rows]) for i in range(len(columns))]
    number_idx = [i for i, k in enumerate(kinds) if k == "number"]
    if not number_idx:
        return None

    if re.search(r"\bpie\b", question, re.IGNORECASE):
        category_idx = next((i for i, kind in enumerate(kinds) if kind == "category"), None)
        if category_idx is not None and len(rows) <= 40:
            y = number_idx[0]
            return {
                "type": "pie",
                "x": columns[category_idx],
                "y": columns[y],
                "title": f"{columns[y]} by {columns[category_idx]}",
            }

    first = 0
    if kinds[first] == "date" and number_idx:
        y = next(i for i in number_idx if i != first)
        return {"type": "line", "x": columns[first], "y": columns[y], "title": f"{columns[y]} over {columns[first]}"}

    if kinds[first] == "category":
        y = number_idx[0]
        if len(rows) > 40:
            return None
        return {"type": "bar", "x": columns[first], "y": columns[y], "title": f"{columns[y]} by {columns[first]}"}

    if kinds[first] == "number" and len(number_idx) >= 2:
        y = next(i for i in number_idx if i != first)
        # a sequential integer first column behaves like an index -> line chart
        return {"type": "scatter", "x": columns[first], "y": columns[y], "title": f"{columns[y]} vs {columns[first]}"}
    return None
