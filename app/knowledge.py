"""Per-workspace knowledge base (the RAG part).

Three kinds of knowledge are indexed and retrieved for every question:
  * schema   - one card per table and per column (types, ranges, example values)
  * glossary - business definitions from uploaded data dictionaries / policy docs
  * example  - verified question -> SQL pairs (grows as users approve answers)
"""
from __future__ import annotations

import re
from pathlib import Path

from app.datastore import TableInfo, describe_column
from app.vectorstore import HybridStore, Item, make_item_id

GLOSSARY_SUFFIXES = {".txt", ".md", ".pdf"}


# --------------------------------------------------------------------- text chunking
def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    chunks: list[str] = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            window_start = start + int(chunk_size * 0.6)
            cut = max(
                text.rfind("\n\n", window_start, end),
                text.rfind(". ", window_start, end),
                text.rfind("\n", window_start, end),
            )
            if cut != -1:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return chunks


def read_glossary_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                pages.append("")
        return "\n\n".join(pages)
    if suffix in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Unsupported glossary file type: {suffix!r} (use .txt, .md or .pdf)")


# --------------------------------------------------------------------- schema cards
def schema_cards(tables: list[TableInfo]) -> list[Item]:
    items: list[Item] = []
    for t in tables:
        col_list = ", ".join(f"{c.name} ({c.dtype})" for c in t.columns)
        text = f"Table {t.name} with {t.n_rows} rows. Columns: {col_list}."
        items.append(Item(make_item_id("schema", text), text, "schema", {"table": t.name}))
        for c in t.columns:
            readable = c.name.replace("_", " ")
            text = (
                f"Column {t.name}.{c.name} ({readable}), type {c.dtype}: {describe_column(c)}."
            )
            items.append(
                Item(make_item_id("schema", text), text, "schema", {"table": t.name, "column": c.name})
            )
    return items


class KnowledgeBase:
    def __init__(self, store: HybridStore) -> None:
        self.store = store

    # -- building -------------------------------------------------------------------
    def rebuild_schema(self, tables: list[TableInfo]) -> int:
        self.store.remove_kind("schema")
        added = self.store.add(schema_cards(tables))
        self.store.save()
        return added

    def add_glossary_text(self, text: str, source: str, chunk_size: int = 900, overlap: int = 150) -> int:
        items = [
            Item(make_item_id("glossary", f"{source}|{i}|{chunk}"), chunk, "glossary", {"source": source})
            for i, chunk in enumerate(chunk_text(text, chunk_size, overlap))
        ]
        added = self.store.add(items)
        self.store.save()
        return added

    def add_glossary_file(self, path: Path) -> int:
        return self.add_glossary_text(read_glossary_file(Path(path)), source=Path(path).name)

    def add_example(self, question: str, sql: str) -> bool:
        question, sql = question.strip(), sql.strip()
        if not question or not sql:
            return False
        item = Item(make_item_id("example", question), question, "example", {"sql": sql})
        added = self.store.add([item]) > 0
        if added:
            self.store.save()
        return added

    # -- retrieval ----------------------------------------------------------------------
    def retrieve(self, query: str, k: int = 8) -> dict[str, list[Item]]:
        return {
            "schema": [h.item for h in self.store.search(query, k=k, kinds={"schema"})],
            "glossary": [h.item for h in self.store.search(query, k=3, kinds={"glossary"})],
            "examples": [h.item for h in self.store.search(query, k=3, kinds={"example"})],
        }

    @staticmethod
    def format_context(retrieved: dict[str, list[Item]]) -> str:
        parts: list[str] = []
        if retrieved.get("schema"):
            parts.append("Relevant schema notes:\n" + "\n".join(f"- {it.text}" for it in retrieved["schema"]))
        if retrieved.get("glossary"):
            parts.append(
                "Business glossary / documentation:\n"
                + "\n".join(f"- {it.text}" for it in retrieved["glossary"])
            )
        if retrieved.get("examples"):
            ex = "\n".join(f"Q: {it.text}\nSQL: {it.meta.get('sql', '')}" for it in retrieved["examples"])
            parts.append("Verified examples of similar questions:\n" + ex)
        return "\n\n".join(parts) if parts else "(no additional context found)"
