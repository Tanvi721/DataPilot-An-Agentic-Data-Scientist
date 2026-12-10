"""Lightweight PII masking applied to query results BEFORE they are shown or sent to the LLM."""
from __future__ import annotations

import re
from typing import Any

_PII_COLUMN = re.compile(
    r"(email|e_mail|phone|mobile|ssn|passport|aadhaar|aadhar|pan_number|credit_card|card_number|iban|password|dob|date_of_birth)",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_LONG_NUMBER = re.compile(r"(?<![\d])\+?\d[\d\s().-]{8,}\d")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def _mask_text(value: str) -> str:
    if _ISO_DATE.match(value):
        return value
    value = _EMAIL.sub("***@***", value)

    def repl(m: re.Match) -> str:
        return "***" if sum(ch.isdigit() for ch in m.group()) >= 10 else m.group()

    return _LONG_NUMBER.sub(repl, value)


def mask_rows(columns: list[str], rows: list[list[Any]]) -> list[list[Any]]:
    pii_cols = {i for i, c in enumerate(columns) if _PII_COLUMN.search(str(c))}
    masked: list[list[Any]] = []
    for row in rows:
        new_row: list[Any] = []
        for i, v in enumerate(row):
            if v is None:
                new_row.append(None)
            elif i in pii_cols:
                new_row.append("***")
            elif isinstance(v, str):
                new_row.append(_mask_text(v))
            else:
                new_row.append(v)
        masked.append(new_row)
    return masked
